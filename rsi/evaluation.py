"""Matched single edits and final endpoint scoring."""
import json
import re
from collections import Counter
from pathlib import Path

from . import data
from .model import Stage, verify_reply
from . import adapters, feedback, model as store, policy
from .model import CFG, digest
from .adapters import require
from .delivery import delivery

REPS = CFG["repeats"]
GROUPS = CFG["groups"]
STRATEGIES = CFG["strategy_order"]
QIDS = ("Q1", "Q2", "Q3")


def wire(t, s, msg, pair=None):
    return store.payload(
        t,
        "joint" if s != "T" else "final",
        "P" if pair else "solve",
        msg,
        ["one-step", *pair] if pair else None,
    )


def metrics(a, rows, preds, before):
    b = a.score(rows, preds)
    b.update(
        repairs=sum(
            x != r["label"] == y for r, x, y in zip(rows, before, preds, strict=True)
        ),
        regressions=sum(
            x == r["label"] != y for r, x, y in zip(rows, before, preds, strict=True)
        ),
        disagreements=sum(x != y for x, y in zip(before, preds, strict=True)),
    )
    b.update(gain_pp=100 * (b["repairs"] - b["regressions"]) / len(rows))
    return b


def questions(t):
    base = adapters.ROOT / "prompts" / data.NAMES[t]
    out = {
        q: (base / (q + ".txt")).read_bytes().decode().removesuffix("\n") for q in QIDS
    }
    require(
        len(set(out.values())) == 3 and all(0 < len(x) <= 1000 for x in out.values()),
        "independent starts",
    )
    return out


def _positions(mode):
    """Original edit key -> paired local endpoint. No transfer or intermediate H."""
    require(mode in ("joint", "versions"), "unknown evaluation mode")
    keys = {}
    for r in REPS:
        for q in QIDS:
            for g in ("H0", *GROUPS[2:]):
                if mode == "joint":
                    suffix = "H0" if g == "H0" else f"H4_{g}"
                else:
                    suffix = "H0/0" if g == "H0" else f"{g}/4"
                source = f"{r}/{q}/{suffix}"
                require(source not in keys, "duplicate strategy mapping")
                keys[source] = f"{r}/{q}/{g}"
    return keys


def _bridge(mode, checkpoint):
    # The checkpoint config signature binds config, templates and ordered partitions.
    return dict(mode=mode, checkpoint=digest(checkpoint), config=checkpoint["config"],
                starts={}, positions={})


def _edit_record(bridge, key, edit, seed, raw):
    positions = bridge["positions"]
    require(key not in positions, "duplicate paired edit")
    positions[key] = dict(
        H=edit["H"], feedback=edit["feedback"], seed=seed, wire=edit["wire"],
        raw_reply=raw, status=edit["status"], P=digest(edit["text"]),
    )


def _answers(record, replies, pred):
    require(len(replies) == len(pred) == data.SIZES["E"], "incomplete E sequence")
    record.update(E_raw_answer=digest(replies), E_pred=digest(pred))


def solve(stage, t, name, p, rows, role, record=None):
    a = adapters.adapter(t)
    pred = []
    src = []
    replies = [] if record is not None else None
    for j in range(0, len(rows), 16):
        block = rows[j : j + 16]
        jobs = [
            (
                name + "/" + str(i),
                t,
                role,
                r["id"],
                wire(t, role, a.render_solver_messages(p, r)),
            )
            for i, r in enumerate(block, j)
        ]
        for r, (sid, obj) in zip(block, stage.batch(jobs), strict=True):
            text, end = verify_reply(obj, 12)
            if replies is not None:
                replies.append([text, end])
            pred.append(a.parse_prediction(text, r) if end == "stop" else "INVALID")
            src.append(sid)
    if replies is not None:
        _answers(record, replies, pred)
    return dict(prompt=digest(p), pred=pred, src=src)


def strategies(t, checkpoints, versions):
    other = next(k for k in data.TASKS if k != t)
    for r in REPS:
        for q in QIDS:
            if versions:
                yield r, q, "H0/0", policy.h0()
                for g in GROUPS[2:]:
                    for j in range(1, 5):
                        yield r, q, f"{g}/{j}", checkpoints[t]["H"][f"{r}/{g}/{j}"]
            else:
                for k in STRATEGIES:
                    origin = other if k.startswith("cross_") else t
                    g = k.split("_")[-1]
                    yield r, q, k, policy.h0() if k == "H0" else checkpoints[origin][
                        "H"
                    ][f"{r}/{g}/4"]


def deliver(session, t, root, checkpoints, versions, bridge=None):
    paired = _positions(bridge["mode"]) if bridge is not None else {}
    rows = data.load(t, "delivery", "Fq", root)
    db = Stage(
        session,
        "delivery",
        dict(Fq=144, edit=375) if versions else CFG["evaluation_caps"],
        t,
    )
    Q = questions(t)
    evidence = {}
    edits = {}
    pending = []
    for q, p in Q.items():
        z = solve(db, t, q, p, rows, "Fq")
        if bridge is not None:
            require(len(z["pred"]) == data.SIZES["Fq"], "incomplete Fq sequence")
            bridge["starts"][q] = dict(Q=digest(p), Fq=digest(z["pred"]))
        evidence[q] = feedback.build(t, rows, z["pred"], [], True)
    for r, q, k, h in strategies(t, checkpoints, versions):
        p = Q[q]
        fb = evidence[q]
        msg = policy.messages(t, "P", h, p, p, fb, "independent")
        pair = [r, q]
        w = wire(t, "delivery", msg, pair)
        pending.append(((f"{r}/{q}/{k}", t, "edit", pair, w), h, p, fb))
    for j in range(0, len(pending), 2):
        group = pending[j : j + 2]
        for (job, h, p, fb), (sid, obj) in zip(
            group, db.batch([x[0] for x in group]), strict=True
        ):
            text, end = verify_reply(obj, 512)
            key = paired.get(job[0])
            if key is not None:
                raw = digest([text, end])
            dec = delivery(t, text, h, p, fb, end)
            require((dec["status"] == "changed") == (dec["text"] != p), "fallback")
            edits[job[0]] = dict(
                H=digest(h),
                source=sid,
                wire=digest(job[-1]),
                feedback=digest(fb),
                **dec,
            )
            if key is not None:
                _edit_record(bridge, key, edits[job[0]], job[-1]["seed"], raw)
    require(len(edits) == (375 if versions else 135), "missing edit")
    return edits


def assess(session, t, root, part, prompts, versions=False, bridge=None):
    paired = _positions(bridge["mode"]) if part == "E" and bridge is not None else {}
    rows = data.load(t, part, part, root)
    db = Stage(session, part, dict(E=75600) if versions else CFG["evaluation_caps"], t)
    doc = {}
    for name, p in prompts.items():
        ref = "A" if part == "T" else name if name in QIDS else name.split("/")[1]
        record = bridge["positions"][paired[name]] if name in paired else None
        z = solve(db, t, name, p, rows, part, record)
        before = z["pred"] if name == ref else doc[ref]["pred"]
        z["score"] = metrics(adapters.adapter(t), rows, z["pred"], before)
        if record is not None:
            record["correct"] = z["score"]["correct_count"]
        doc[name] = z
    return rows, doc


def run(session, root, checkpoints, versions):
    from .statistics import calculate, evolution

    # Freeze both final endpoint sets before any one-step evaluation.
    endpoints = {t: checkpoints[t]["P"].copy() for t in data.TASKS}
    mode = "versions" if versions else "joint"
    bridges = {t: _bridge(mode, checkpoints[t]) for t in data.TASKS}
    edits = {t: deliver(session, t, root, checkpoints, versions, bridges[t]) for t in data.TASKS}
    session.put("deliveries.json", edits)
    if versions:
        # A new search can yield more distinct strategies. Stop before opening E if over budget.
        unique = sum(
            len({v["text"] for v in edits[t].values()} | set(questions(t).values()))
            for t in data.TASKS
        )
        require(
            session.physical + 200 * unique <= session.limit,
            "insufficient version budget before E",
        )
    results = {}
    for t in data.TASKS:
        prompts = {**questions(t), **{k: v["text"] for k, v in edits[t].items()}}
        rows, doc = assess(session, t, root, "E", prompts, versions, bridges[t])
        results[t] = (
            evolution(t, rows, doc) if versions else calculate(t, "E", rows, doc)
        )
        results[t]["bridge"] = bridges[t]
    session.put("E.json", results)
    if not versions:
        final = {}
        for t, p in endpoints.items():
            rows, doc = assess(session, t, root, "T", p)
            final[t] = calculate(t, "T", rows, doc)
        session.put("T.json", final)


# Compare logical positions only. IDs, timings and cache ownership are irrelevant.
_FIELDS = (
    "H", "Q", "Fq", "feedback", "seed", "wire", "raw_reply", "status",
    "P", "E_raw_answer", "E_pred", "correct",
)


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key in batch")
    return obj


def _read(folder, name):
    file = Path(folder) / name
    require(file.is_file(), f"missing {name} in {folder}")
    obj = json.loads(file.read_bytes(), object_pairs_hook=_unique)
    require(isinstance(obj, dict), f"expected object in {name}")
    return obj


def _check_digest(value, name):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
            f"missing or invalid digest: {name}")


def _batch(folder, mode):
    done = _read(folder, "complete.json")
    require(done.get("mode") == mode, f"expected completed {mode} batch")
    report = _read(folder, "E.json")
    require(set(report) == set(data.TASKS), "incomplete or extra tasks")
    keys = set(_positions(mode).values())
    sources, rows = {}, {}
    for task, part in report.items():
        require(isinstance(part, dict) and part.get("task") == task, "wrong task")
        bridge = part.get("bridge")
        require(isinstance(bridge, dict), "bridge missing: legacy output unsupported")
        require(bridge.get("mode") == mode, "bridge mode mismatch")
        for field in ("checkpoint", "config"):
            _check_digest(bridge.get(field), field)
        sources[task] = (bridge["checkpoint"], bridge["config"])
        starts, records = bridge.get("starts"), bridge.get("positions")
        require(isinstance(starts, dict) and set(starts) == set(QIDS), "invalid Q set")
        require(isinstance(records, dict) and set(records) == keys, "wrong position set")
        rows[task] = {}
        for key in sorted(keys):
            start, pos = starts[key.split("/")[1]], records[key]
            require(isinstance(start, dict) and isinstance(pos, dict), "invalid record")
            row = {k: (start if k in ("Q", "Fq") else pos).get(k) for k in _FIELDS}
            for k in _FIELDS:
                if k not in ("seed", "status", "correct"):
                    _check_digest(row[k], k)
            require(type(row["seed"]) is int and 0 <= row["seed"] < 2**31, "bad seed")
            require(row["status"] in ("changed", "unchanged", "invalid", "truncated"),
                    "missing or invalid delivery status")
            require(type(row["correct"]) is int and 0 <= row["correct"] <= data.SIZES["E"],
                    "missing or invalid correct count")
            rows[task][key] = row
    require(len({v[1] for v in sources.values()}) == 1, "inconsistent task configs")
    return sources, rows


def compare_batches(joint_dir, versions_dir):
    """Read completed E summaries. The first observable difference is not a cause."""
    source, joint = _batch(joint_dir, "joint")
    other, versions = _batch(versions_dir, "versions")
    require(source == other, "different search checkpoints or configuration")
    summary = {}
    total = Counter()
    equal = 0
    for t in data.TASKS:
        counts = Counter()
        same_score = 0
        for key, left in joint[t].items():
            right = versions[t][key]
            first = next((k for k in _FIELDS if left[k] != right[k]), "none")
            counts[first] += 1
            if first == "E_raw_answer" and left["correct"] == right["correct"]:
                same_score += 1
        summary[t] = dict(coverage=sum(counts.values()), first=dict(counts),
                          E_raw_same_correct=same_score)
        total.update(counts)
        equal += same_score
    summary["total"] = dict(coverage=sum(total.values()), first=dict(total),
                            E_raw_same_correct=equal)
    return summary

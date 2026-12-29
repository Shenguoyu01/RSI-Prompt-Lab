"""A single intervention at the fixed third round, without continuing search."""

from .model import CFG, Stage, digest as dig, need
from . import evaluation as engine
from . import data
from .delivery import copied

from .comparison import (
    TS,
    RS,
    XS,
    QS,
    ARMS,
    DIRS,
    allentries,
    inputs,
    task,
    rep,
    stage_check,
    role_map,
    covered,
    request,
    order,
    fork,
    gate,
)
import numpy as np


def parse_reply(o, w):
    need(
        o["model"] == w["model"] and o["id"] and len(o["choices"]) == 1,
        "response identity",
    )
    c = o["choices"][0]
    u = o["usage"]
    need(
        c["index"] == 0
        and c["message"]["role"] == "assistant"
        and isinstance(c["message"]["content"], str)
        and c["finish_reason"] in ("stop", "length"),
        "technical",
    )
    need(
        0 < u["prompt_tokens"] <= 8192 - w["max_tokens"]
        and 0 <= u["completion_tokens"] <= w["max_tokens"]
        and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"],
        "token accounting",
    )
    return c["message"]["content"], c["finish_reason"]


def solve(s, db, t, p, rr, name, role):
    a = s.adapters.adapter(t)
    pred = []
    source = []
    for j in range(0, len(rr), 16):
        jobs = []
        for i, v in enumerate(rr[j : j + 16], j):
            m = a.render_solver_messages(p, v)
            w = (
                s.store.payload(t, "search", "gate_solve", m, None)
                if role in ("baseline", "G")
                else s.wire(t, "delivery" if role == "Fq" else "E", m)
            )
            jobs.append((name + "/" + str(i), t, role, v["id"], w))
        for row, (sid, o), job in zip(
            rr[j : j + 16], db.batch(jobs), jobs, strict=True
        ):
            text, end = parse_reply(o, job[-1])
            source.append(sid)
            pred.append(a.parse_prediction(text, row) if end == "stop" else "INVALID")
    return dict(pred=pred, source=source, P=dig(p), score=a.score(rr, pred))


def measure(s, db, x):
    result = {}
    for j in range(0, len(x["plan"]), 2):
        batch = x["plan"][j : j + 2]
        items = []
        for row in batch:
            k = row["entry"]
            a = row["arm"]
            v = x["entries"][k]
            w = request(s, k, v, a, row["snapshot"])
            need(
                dig(w) == row["wire"]
                and int(row["seed"]) == w["seed"]
                and fork(k, v, a) == row["fork_id"],
                "binding",
            )
            items.append((k + "/" + a, task(k), "H", [rep(k), k.split("/")[2], 3], w))
        for row, (sid, o), item in zip(batch, db.batch(items), items, strict=True):
            name, t, _, _, w = item
            v = x["entries"][row["entry"]]
            text, end = parse_reply(o, w)
            z = s.policy.parse(
                t,
                "H",
                text,
                v["actor"],
                v["target"],
                v["fb"],
                "local",
                truncated=end == "length",
            )
            z["original"] = z["status"]
            if z["status"] == "changed":
                f = v["fb"]
                match = copied(
                    [z["patch"]["replacement"]],
                    f["error_examples"] + f["correct_examples"],
                )
                if match:
                    z.update(text=v["target"], status="invalid", reason="copy_" + match)
            need((z["status"] == "changed") == (z["text"] != v["target"]), "fallback")
            result[name] = dict(
                **z, source=sid, wire=dig(w), finish=end, fork=row["fork_id"]
            )
    covered(result, [e + "/" + a for e in allentries() for a in ARMS])
    return result


def gating(s, db, x):
    actions = x["actors"]
    base = {}
    probes = {}
    scores = {}
    decisions = {}
    for t in TS:
        p = s.adapters.adapter(t).get_initial_prompt()
        base[t] = solve(s, db, t, p, x["G"][t], t + "/P0", "baseline")
    for name, h in actions.items():
        t = task(name)
        p = s.adapters.adapter(t).get_initial_prompt()
        f = x["anchors"][t]
        need(not f["previous_edits"], "anchor")
        jobs = []
        for j, direction in enumerate(DIRS, 1):
            w = s.store.payload(
                t,
                "search",
                "probe",
                s.policy.messages(t, "P", h, p, p, f, direction),
                ["probe", rep(name), 3, j],
            )
            jobs.append((name + "/probe/" + str(j), t, "probe", [rep(name), j], w))
        probes[name] = []
        for j, ((sid, o), job) in enumerate(zip(db.batch(jobs), jobs, strict=True)):
            raw, finish = parse_reply(o, job[-1])
            z = s.policy.parse(
                t, "P", raw, h, p, f, DIRS[j], truncated=finish == "length"
            )
            probes[name].append(
                dict(
                    **z,
                    source=sid,
                    direction=DIRS[j],
                    substitution=z["status"] != "changed",
                )
            )
    # The full two-direction probe set is fixed before new probe scores are read.
    for name, pp in probes.items():
        t = task(name)
        scores[name] = []
        for j, z in enumerate(pp, 1):
            b = (
                base[t]
                if z["substitution"]
                else solve(s, db, t, z["text"], x["G"][t], name + "/G/" + str(j), "G")
            )
            z["measurement"] = b
            scores[name].append(b["score"]["correct_count"])
    for e in allentries():
        for arm in ARMS:
            name = e + "/" + arm
            decisions[name] = (
                gate(
                    scores[e + "/O"],
                    scores[name],
                    base[task(e)]["score"]["correct_count"],
                )
                if name in actions
                else "no_valid_change"
            )
    return dict(base=base, probes=probes, values=scores, decisions=decisions)


def delivery(s, db, x):
    base = {}
    edits = {}
    pending = []
    for t in TS:
        rr = x["Fq"][t]
        base[t] = {}
        for q in QS:
            p = x["Q"][t][q]
            b = solve(s, db, t, p, rr, t + "/" + q, "Fq")
            base[t][q] = dict(
                **b, Q=p, feedback=s.feedback.build(t, rr, b["pred"], [], True)
            )
    for key, h in x["actors"].items():
        t = task(key)
        for q in QS:
            b = base[t][q]
            p = b["Q"]
            f = b["feedback"]
            pair = [rep(key), q]
            w = s.wire(
                t,
                "delivery",
                s.policy.messages(t, "P", h, p, p, f, "independent"),
                pair,
            )
            pending.append(((key + "/" + q, t, "edit", pair, w), (h, p, f)))
    for j in range(0, len(pending), 2):
        group = pending[j : j + 2]
        for (item, (h, p, f)), (sid, o) in zip(
            group, db.batch([g[0] for g in group]), strict=True
        ):
            name, t, _, pair, w = item
            raw, end = parse_reply(o, w)
            z = s.delivery(t, raw, h, p, f, end)
            need((z["status"] == "changed") == (z["text"] != p), "P fallback")
            edits[name] = dict(
                **z, H=dig(h), feedback=dig(f), source=sid, seed=w["seed"], wire=dig(w)
            )
    return dict(base=base, edits=edits)


def valid_map(m, keys):
    covered(m, [e + "/" + a for e in allentries() for a in ARMS])
    want = set()
    for name, v in m.items():
        old = name.rsplit("/", 1)[0] + "/O"
        need(
            set(v) == set("OUCA")
            and v["O"] == old
            and v["U"] in (None, name)
            and v["C"] == (v["U"] or old)
            and v["A"] in {old, v["C"]},
            "invalid roles",
        )
        want.update([old, v["C"]])
    covered(keys, [k + "/" + q for k in want for q in QS])


def evaluate(s, db, x):
    v = {}
    for t in TS:
        rr = x["E"][t]
        for q in QS:
            k = t + "/" + q
            v[k] = solve(s, db, t, x["Q"][t][q], rr, k, "Q")
        for k, p in x["P"].items():
            if task(k) != t:
                continue
            b = solve(s, db, t, p, rr, k, "score")
            b["score"] = s.metrics(
                s.adapters.adapter(t),
                rr,
                b["pred"],
                v[t + "/" + k.split("/")[-1]]["pred"],
            )
            v[k] = b
    return v


PAIRS = [("FULL", "BASE"), ("FULL", "NUM"), ("NUM", "BASE")]


def designs():
    for a in ARMS:
        for m in ("Pre", "Post", "Gate"):
            yield m, a, "O" if m != "Gate" else "C"
    for a, b in PAIRS:
        for m in ("Pre", "Post", "Gate"):
            yield m, a, b


def endpoints(e, m, a, b, mapping):
    x = mapping[e + "/" + a]
    y = mapping.get(e + "/" + b)
    if m == "Gate":
        return [(x["A"], x["C"])] + ([(y["C"], y["A"])] if y else [])
    k = {"Pre": "C", "Post": "A"}[m]
    return [(x[k], y[k] if y else x["O"])]


def aggregate(values):
    v = np.array(values, dtype=float)
    need(len(v) == 5, "five clusters")
    return dict(
        mean=float(v.mean()),
        sd=float(v.std(ddof=1)),
        wins=int(sum(v > 0)),
        ties=int(sum(v == 0)),
        losses=int(sum(v < 0)),
        worst=RS[int(np.argmin(v))],
        loo_min=float((v.sum() - v.max()) / 4),
        loo_max=float((v.sum() - v.min()) / 4),
    )


def statistics(y, sc, mapping):
    effects = []
    seedrows = []
    entries = []
    fixes = []
    detail = []
    for t in TS:
        ids = [r["id"] for r in y[t]]
        need(len(set(ids)) == len(ids) == 200, "E dimension")
        truth = np.array([r["label"] for r in y[t]])
        p = {k: np.array(v["pred"]) for k, v in sc.items() if task(k) == t}
        hits = {k: (v == truth).astype(int) for k, v in p.items()}
        ix = np.random.default_rng(2026).integers(0, 200, (10000, 200), dtype=np.int64)
        counts = np.array([np.bincount(i, minlength=200) for i in ix], dtype=float)
        for e in inputs(t):
            for a in ARMS:
                v = mapping[e + "/" + a]
                tot = {
                    k: sum(hits[v[k] + "/" + q].sum() for q in QS)
                    for k in ["C", "A", "O"]
                }
                pre = int(tot["C"] - tot["O"])
                post = int(tot["A"] - tot["O"])
                entries.append(
                    dict(
                        entry=e,
                        arm=a,
                        n=600,
                        old=int(tot["O"]),
                        proposed=int(tot["C"]),
                        active=int(tot["A"]),
                        pre_net=pre,
                        post_net=post,
                        gate_net=post - pre,
                        Pre=pre / 6,
                        Post=post / 6,
                        Gate=(post - pre) / 6,
                    )
                )
        for m, a, b in designs():
            net = np.zeros((5, 2, 3, 200), dtype=np.int32)
            rx = rg = dis = 0
            for i, r in enumerate(RS):
                for j, g in enumerate(XS):
                    e = f"{t}/{r}/{g}"
                    pairs = endpoints(e, m, a, b, mapping)
                    for l, q in enumerate(QS):
                        for left, right in pairs:
                            k = left + "/" + q
                            h = right + "/" + q
                            diff = hits[k] - hits[h]
                            net[i, j, l] += diff
                            if len(pairs) == 1:
                                repair = int(sum(diff > 0))
                                loss = int(sum(diff < 0))
                                disag = int(sum(p[k] != p[h]))
                                rx += repair
                                rg += loss
                                dis += disag
                                fixes.append(
                                    dict(
                                        entry=e,
                                        metric=m,
                                        left=a,
                                        right=b,
                                        Q=q,
                                        repairs=repair,
                                        regressions=loss,
                                        disagree=disag,
                                        net=repair - loss,
                                    )
                                )
                    detail.append(
                        dict(
                            entry=e,
                            metric=m,
                            left=a,
                            right=b,
                            **{q: int(net[i, j, k].sum()) for k, q in enumerate(QS)},
                            net=int(net[i, j].sum()),
                            pp=net[i, j].sum() / 6,
                        )
                    )
            byseed = net.sum(axis=(1, 2, 3))
            v = byseed / 12
            for i, r in enumerate(RS):
                seedrows.append(
                    dict(
                        task=t,
                        metric=m,
                        left=a,
                        right=b,
                        repeat=r,
                        net=byseed[i],
                        pp=v[i],
                        loo=(byseed.sum() - byseed[i]) / 48,
                        **{q: net[i, :, k, :].sum() for k, q in enumerate(QS)},
                    )
                )
            lo, hi = np.quantile(
                (counts @ net.sum(axis=(0, 1, 2))) / 60, [0.025, 0.975], method="linear"
            )
            if m != "Gate" or b == "C":
                need(rx - rg == net.sum(), "direction")
            else:
                rx = rg = dis = ""
            effects.append(
                dict(
                    task=t,
                    metric=m,
                    left=a,
                    right=b,
                    primary=int((m, a, b) == ("Pre", "FULL", "BASE")),
                    net=net.sum(),
                    n=6000,
                    **aggregate(v),
                    low=lo,
                    high=hi,
                    repairs=rx,
                    regressions=rg,
                    disagree=dis,
                    **{q: net[:, :, k, :].sum() for k, q in enumerate(QS)},
                )
            )
    return dict(
        contrasts=effects,
        by_seed=seedrows,
        entries=entries,
        by_question=detail,
        changes=fixes,
    )


def length_guard(path):
    from tokenizers import Tokenizer

    need(data.sha(path.read_bytes()) == CFG["tokenizer_sha256"], "different tokenizer")
    tok = Tokenizer.from_file(str(path))

    def validate(role, w):
        stage_check(role, w)
        chat = (
            "".join(
                "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
                for m in w["messages"]
            )
            + "<|im_start|>assistant\n"
        )
        n = len(tok.encode(chat, add_special_tokens=False).ids)
        need(0 < n <= 8192 - w["max_tokens"], "context length")
        return n

    return validate


def _proposal_record(v):
    """Project the checked third-round proposal, independently of gate acceptance."""
    section = evidence = None
    if v["status"] == "changed":
        patch = v.get("patch")
        need(
            isinstance(patch, dict)
            and all(isinstance(patch.get(k), str) and patch[k] for k in ("section", "evidence_id")),
            "changed proposal missing section or evidence_id",
        )
        section, evidence = patch["section"], patch["evidence_id"]
    return dict(
        status=v["status"], reason=v["reason"], source=v["source"], H=dig(v["text"]),
        section=section, evidence_id=evidence,
    )


def run(session, root, checkpoints, validate):
    from .checkpoints import branches

    session.validate = validate

    def stage(key):
        return Stage(session, key, CFG["fork_caps"][key])

    def parts(which, name):
        return {t: data.load(t, which, name, root) for t in TS}

    entries = {}
    anchors = {}
    for t in TS:
        subset, anchors[t] = branches(t, checkpoints[t], root)
        entries.update(subset)
    covered(entries, allentries())
    plan = []
    for k, a in order():
        v = entries[k]
        w = request(engine, k, v, a, dig(v))
        validate("H", w)
        plan.append(
            dict(
                entry=k,
                arm=a,
                snapshot=dig(v),
                wire=dig(w),
                seed=w["seed"],
                fork_id=fork(k, v, a),
            )
        )
    session.put("plan.json", plan)
    proposals = measure(engine, stage("A"), dict(plan=plan, entries=entries))
    _, actors = role_map(entries, proposals, {k: "pending" for k in proposals})
    gates = gating(
        engine, stage("B"), dict(actors=actors, anchors=anchors, G=parts("gate", "G"))
    )
    mapping, actors = role_map(entries, proposals, gates["decisions"])
    session.put(
        "gate.json",
        dict(
            roles=mapping,
            values=gates["values"],
            decisions=gates["decisions"],
            proposals={k: _proposal_record(v) for k, v in proposals.items()},
        ),
    )
    Q = {t: engine.questions(t) for t in TS}
    result = delivery(
        engine, stage("C"), dict(actors=actors, Q=Q, Fq=parts("delivery", "Fq"))
    )
    prompts = {k: v["text"] for k, v in result["edits"].items()}
    valid_map(mapping, prompts)
    session.put("deliveries.json", result["edits"])
    rows = parts("E", "E")
    sc = evaluate(engine, stage("E"), dict(E=rows, Q=Q, P=prompts))
    session.put("effects.json", statistics(rows, sc, mapping))

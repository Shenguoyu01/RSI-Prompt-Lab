"""One scheduler for both tasks. It receives only stage-authorized examples."""
from .model import need, digest, payload
from . import policy, feedback
from .adapters import adapter

DIRECTIONS = ("conservative", "alternative")


def winner(candidates):
    eligible = [
        x
        for x in candidates
        if x["status"] == "changed"
        and x["delta_correct"] is not None
        and x["delta_correct"] > 0
    ]
    return (
        max(eligible, key=lambda x: (x["delta_correct"], -x["index"]))["index"]
        if eligible
        else 0
    )


def inherit(old, new, baseline):
    need(
        len(old) == len(new) == 2
        and all(type(x) == int for x in [*old, *new, baseline]),
        "missing probe score",
    )
    a, b = sum(old), sum(new)
    if b == a:
        return False, "tie"
    if b < a:
        return False, "worse_than_old"
    if b <= baseline * 2:
        return False, "not_above_baseline"
    return True, "strict_double_win"


def change(rows, u, v):
    a = b = diff = 0
    for r, x, y in zip(rows, u, v, strict=True):
        a += x != r["label"] == y
        b += x == r["label"] != y
        diff += x != y
    return dict(repairs=a, regressions=b, disagreements=diff)


def roles(group, initial, old):
    """Actor goes into the system instruction, target into the editable user field."""
    return (old if group.startswith("D") else initial, initial if group == "C" else old)


def shared_origin(group, rep, rd):
    origin = "X-L" if "-" in group else "C"
    return f"{rep}/{origin}/1" if rd == 1 and group not in ("B", origin) else None


def candidate_skip(edits, i):
    e = edits[i - 1]
    if (
        i == 2
        and e["status"] == "changed"
        and edits[0]["status"] == "changed"
        and e["text"] == edits[0]["text"]
    ):
        e["status"] = "duplicate"
        e["reason"] = "duplicate"
    return e["status"] if e["status"] in ("invalid", "truncated") else None


def probe_result(result, baseline, skip):
    need((result is None) == (skip is not None), "unresolved probe")
    return (baseline if skip else result)["score"]["correct_count"]


def advance(active, parent, vs, edits, win):
    """P competes with its parent. Active H survives even when both P edits lose."""
    return (
        active,
        edits[win - 1]["text"] if win else parent,
        edits[win - 1]["validation"] if win else vs,
    )


class Schedule:
    def __init__(self, store, parts):
        self.db = store
        self.task = store.task
        self.stage = store.stage
        self.ad = adapter(self.task)
        self.p0 = self.ad.get_initial_prompt()
        self.h0 = policy.h0()
        self.parts = parts

    def classify(self, base, p, part, share=None, gate=False, skip=None):
        role = "gate_solve" if gate else "solve"
        rows = self.parts[part]
        need((part == "G") == gate, "gate partition")
        if skip:
            for j in range(len(rows)):
                self.db.skip(
                    f"{base}/{j}", role, skip, f"{share}/{j}" if share else None
                )
            return None

        def single(j):
            row = rows[j]
            msg = self.ad.render_solver_messages(p, row)
            wire = payload(self.task, self.stage, role, msg, None)
            out = self.db.request(
                f"{base}/{j}", role, wire, f"{share}/{j}" if share else None
            )
            pred = (
                self.ad.parse_prediction(out["text"], row)
                if out["finish"] == "stop"
                else "INVALID"
            )
            return pred, out["source"]

        items = self.db.parallel("solve", single, range(len(rows)))
        pred = [k[0] for k in items]
        return dict(
            prefix=base,
            part=part,
            prompt_id=digest(p),
            pred=pred,
            sources=[k[1] for k in items],
            score=self.ad.score(rows, pred),
        )

    def edit(
        self,
        slot,
        kind,
        actor,
        target,
        parent,
        fb,
        style,
        stream,
        share=None,
        probe=False,
    ):
        role = "probe" if probe else kind
        messages = policy.messages(self.task, kind, actor, target, parent, fb, style)
        wire = payload(self.task, self.stage, role, messages, stream)
        raw = self.db.request(slot, role, wire, share)
        parsed = policy.parse(
            self.task,
            kind,
            raw["text"],
            actor,
            target,
            fb,
            style,
            truncated=raw["finish"] == "length",
        )
        return dict(
            slot=slot,
            role=role,
            style=style,
            actor=actor,
            target=target,
            raw=raw["text"],
            finish=raw["finish"],
            source=raw["source"],
            wire_hash=raw["wire_hash"],
            seed=raw["seed"],
            feedback_id=digest(fb),
            **parsed,
        )

    def gate(self, base, rep, rd, h, old, fb, baseline):
        mark = base + "/gate"
        candidates = []
        valid = h["status"] == "changed" and h["text"] != old
        for version, actor in [("old", old), ("new", h["text"])]:

            def probe(i):
                prefix = mark + "/" + version + "/" + str(i)
                if not valid:
                    self.db.skip(prefix, "probe", "not_changed")
                    return None
                return self.edit(
                    prefix,
                    "P",
                    actor,
                    self.p0,
                    self.p0,
                    fb,
                    DIRECTIONS[i - 1],
                    ["probe", rep, rd, i],
                    probe=True,
                )

            edits = self.db.parallel("edit", probe, [1, 2])
            for i, edit in enumerate(edits, 1):
                prefix = mark + "/" + version + "/" + str(i) + "/G"
                skip = (
                    "not_changed"
                    if not edit
                    else edit["status"]
                    if edit["status"] != "changed"
                    else None
                )
                result = self.classify(
                    prefix, edit["text"] if edit else self.p0, "G", gate=True, skip=skip
                )
                if edit:
                    candidates.append(
                        dict(
                            version=version,
                            index=i,
                            edit=edit,
                            result=result,
                            delivered_correct=probe_result(result, baseline, skip),
                            substitution=skip,
                        )
                    )
        b = baseline["score"]["correct_count"]
        values = [v["delivered_correct"] for v in candidates]
        if valid:
            accepted, reason = inherit(values[:2], values[2:], b)
        else:
            accepted, reason = False, "no_valid_change"
        return dict(
            eligible=valid,
            baseline=b,
            accepted=accepted,
            reason=reason,
            probes=candidates,
            anchor_feedback=digest(fb),
            old_mean=sum(values[:2]) / 2 if valid else None,
            new_mean=sum(values[2:]) / 2 if valid else None,
        )

    def search(self, groups, repeats):
        need(set(self.parts) == {"F", "V", "G"}, "partitions")

        records = []
        anchor = None
        baseline = None
        for rep in repeats:
            for group, rounds in groups:
                enhanced = "-" in group
                gated = group.endswith("-G")
                parent = self.p0
                old = self.h0
                prev = []
                vs = None
                for rd in range(1, rounds + 1):
                    base = f"{rep}/{group}/{rd}"
                    share = shared_origin(group, rep, rd)
                    link = lambda suf: share + suf if share else None
                    fs = self.classify(base + "/F", parent, "F", link("/F"))
                    if rd == 1:
                        vs = self.classify(
                            base + "/parent", parent, "V", link("/parent")
                        )
                    fb = feedback.build(
                        self.task, self.parts["F"], fs["pred"], prev, enhanced
                    )
                    if enhanced and rd == 1:
                        if anchor is None:
                            anchor = fb
                        need(
                            fb == anchor and parent == self.p0 and not prev,
                            "fixed anchor",
                        )
                    # H is checked independently of the competition between P candidates.
                    h = None
                    gate = None
                    active = self.h0
                    if group != "B":
                        actor, target = roles(group, self.h0, old)
                        h = self.edit(
                            base + "/H",
                            "H",
                            actor,
                            target,
                            parent,
                            fb,
                            "local" if enhanced else "original",
                            ["H", rep, rd],
                            link("/H"),
                        )
                        active = h["text"]
                        if gated and rd > 1:
                            if baseline is None:
                                baseline = self.classify(
                                    "baseline/G", self.p0, "G", gate=True
                                )
                            gate = self.gate(base, rep, rd, h, old, anchor, baseline)
                            active = h["text"] if gate["accepted"] else old

                    def candidate(i):
                        suf = "/P" + str(i)
                        return self.edit(
                            base + suf,
                            "P",
                            active,
                            parent,
                            parent,
                            fb,
                            DIRECTIONS[i - 1] if enhanced else "original",
                            ["P", rep, rd, i],
                            link(suf),
                        )

                    edits = self.db.parallel("edit", candidate, [1, 2])
                    for i, e in enumerate(edits, 1):
                        skip = candidate_skip(edits, i)
                        suf = "/V" + str(i)
                        v = self.classify(
                            base + suf, e["text"], "V", link(suf), skip=skip
                        )
                        parent_hits = vs["score"]["correct_count"]
                        observed = (
                            v["score"]["correct_count"] - parent_hits if v else None
                        )
                        delta = 0 if e["status"] == "unchanged" else observed
                        changes = (
                            change(self.parts["V"], vs["pred"], v["pred"])
                            if v
                            else dict(
                                repairs=None, regressions=None, disagreements=None
                            )
                        )
                        e.update(
                            index=i,
                            validation=v,
                            sample_count=len(self.parts["V"]),
                            parent_correct=parent_hits,
                            observed_delta_correct=observed,
                            delta_correct=delta,
                            delivered_gain=delta or 0,
                            **changes,
                        )
                    win = winner(edits)
                    for e in edits:
                        e["accepted"] = e["index"] == win
                        e["decision"] = (
                            "accepted"
                            if e["accepted"]
                            else e["status"]
                            if e["status"] != "changed"
                            else "lower_priority"
                            if e["delta_correct"] > 0
                            else "no_strict_gain"
                        )
                    next_h, retained, kept = advance(active, parent, vs, edits, win)
                    record = dict(
                        prefix=base,
                        repeat=rep,
                        group=group,
                        round=rd,
                        shared=share,
                        parent_p=parent,
                        parent_h=old,
                        F=fs,
                        parent=vs,
                        feedback=fb,
                        h=h,
                        before_gate=h["text"] if h else self.h0,
                        gate=gate,
                        effective_h=active,
                        candidates=edits,
                        winner=win,
                        kept_p=retained,
                        kept=kept,
                    )
                    self.db.checkpoint(base, record)
                    records.append(record)
                    # Compute the edit history against the original parent before advancing.
                    prev = feedback.history(parent, edits, enhanced)
                    old = next_h
                    parent = retained
                    vs = kept
        return self.db.finish(records)

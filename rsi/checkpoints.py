"""Project search into immutable endpoints and the pre-intervention state."""
import json
from .adapters import adapter, ROOT
from .model import CFG, digest, need
from . import feedback, data, policy


def signature():
    prompts = {
        p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf8")
        for p in (ROOT / "prompts").rglob("*.txt")
    }
    return digest([CFG, prompts, [data.index(t) for t in data.TASKS]])


def entry(t, r, g, two, three):
    # The third-round outcome must never be a feature at the entrance.
    h = two["h"]
    m = two["gate"]
    patch = h.get("patch") or {}
    vals = [p["delivered_correct"] for p in m["probes"]]
    good = h["status"] in ("changed", "unchanged")
    rec = dict(
        old=two["parent_h"],
        proposal=two["before_gate"],
        event=[t, t, r, g, 2],
        status=h["status"],
        reason=h["reason"],
        section=patch.get("section") if good else None,
        evidence=patch.get("evidence_id") if good else None,
        gate=dict(
            old=vals[:2],
            new=vals[2:],
            substitution=[p["substitution"] for p in m["probes"]],
            **{k: m[k] for k in ["eligible", "accepted", "baseline", "reason"]},
        ),
    )
    return dict(
        source=t,
        id=f"{t}/{r}/{g}",
        round=3,
        actor=three["h"]["actor"],
        target=two["effective_h"],
        parent=two["kept_p"],
        pred=three["F"]["pred"],
        history=three["feedback"]["previous_edits"],
        base=three["h"]["wire_hash"],
        r2=rec,
    )


def freeze(t, records):
    H = {k: x["effective_h"] for k, x in records.items()}
    P = {"A": adapter(t).get_initial_prompt()}
    fixed = {}
    for k, x in records.items():
        if x["round"] == 4:
            P[k.rsplit("/", 1)[0]] = x["kept_p"]
        if x["round"] == 3 and x["group"].endswith("-G"):
            item = entry(t, x["repeat"], x["group"], records[k[:-1] + "2"], x)
            fixed[item["id"]] = item
    anchor = records.get("5/X-L/1")
    return dict(
        task=t,
        config=signature(),
        H=H,
        P=P,
        fixed=fixed,
        anchor=anchor["F"]["pred"] if anchor else None,
    )


def read(t, folder):
    x = json.loads((folder / "checkpoint.json").read_bytes())
    status = json.loads((folder / "complete.json").read_bytes())
    need(
        status["mode"] == "search" and status["result"] == digest(x),
        "incomplete or changed search",
    )
    need(x["task"] == t and x["config"] == signature(), "different inputs")
    endpoints = [f"{r}/{g}" for r in CFG["repeats"] for g in CFG["groups"]]
    need(
        set(x["P"]) == {"A", *endpoints}
        and x["P"]["A"] == adapter(t).get_initial_prompt(),
        "full search required",
    )
    need(
        set(x["H"]) == {f"{e}/{j}" for e in endpoints for j in range(1, 5)},
        "versions missing",
    )
    for k, h in x["H"].items():
        if "-" in k:
            policy.sections(h)
        else:
            need(policy._original_sections(h), "bad policy")
    return x


def branches(t, x, root):
    rows = data.load(t, "search", "F", root)
    anchor = feedback.build(t, rows, x["anchor"], [], True)
    entries = {}
    for k, v in x["fixed"].items():
        item = v.copy()
        item["fb"] = feedback.build(
            t, rows, item.pop("pred"), item.pop("history"), True
        )
        need(
            k.startswith(t + "/") and v["target"] == x["H"][k.split("/", 1)[1] + "/2"],
            "wrong entrance",
        )
        entries[k] = item
    return entries, anchor

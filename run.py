"""One offline/explicit-live interface. No connection on import."""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from rsi import adapters, checkpoints, data, evaluation, intervention, policy, search
from rsi.model import CFG, Session, Stage, digest, need, payload

TASKS = {v: k for k, v in data.NAMES.items()}
LIMITS = dict(
    search=CFG["search_cap"],
    baseline=600,
    joint=2 * sum(CFG["evaluation_caps"].values()),
    versions=CFG["versions_cap"],
    fork=CFG["fork_cap"],
)


def plan(groups, seed):
    chosen = CFG["groups"] if groups == ["all"] else groups
    need(
        len(set(chosen)) == len(chosen) and set(chosen) <= set(CFG["groups"]),
        "group selection",
    )
    repeats = CFG["repeats"] if seed == "all" else [int(seed)]
    need(set(repeats) <= set(CFG["repeats"]), "seed")
    rounds = {g: CFG["rounds"] for g in chosen}
    for g in chosen:
        if g != "B":
            rounds.setdefault("X-L" if "-" in g else "C", 1)
    return [(g, rounds[g]) for g in CFG["groups"] if g in rounds], repeats


def resources(t):
    a = adapters.adapter(t)
    for k in [
        "H0",
        "P0",
        "arc_P0",
        "arc_solve",
        "classify",
        "edit",
        "arc_edit",
        "active",
        *policy.STYLES["P"] - {"original"},
        "local",
    ]:
        need(adapters.prompt(k).strip(), "empty template " + k)
    h = policy.h0()
    policy.sections(h)
    p = a.get_initial_prompt()
    for kind, styles in policy.STYLES.items():
        for style in styles:
            msg = policy.messages(t, kind, h, h if kind == "H" else p, p, {}, style)
            need(h in msg[0]["content"], "missing actor")
    evaluation.questions(t)
    data.index(t)
    need(
        CFG["rounds"] == 4 and CFG["candidates"] == 2 and CFG["dtype"] == "bfloat16",
        "design",
    )
    return a


def check(root):
    for t in data.TASKS:
        a = resources(t)
        if root:
            allrows = []
            for stage in ["search", "delivery", "E", "T"]:
                for name in data.ACCESS[stage]:
                    rows = data.load(t, stage, name, root)
                    for row in rows:
                        a.validate_example(row)
                        need(
                            a.parse_prediction(row["label"], row) == row["label"],
                            "label",
                        )
                        payload(
                            t,
                            stage,
                            "solve",
                            a.render_solver_messages(a.get_initial_prompt(), row),
                            None,
                        )
                    allrows.extend(rows)
            data.identity(t, allrows)
        print(
            data.NAMES[t],
            sum(data.SIZES.values()),
            "members | prompts OK |",
            "data verified" if root else "external data not checked",
        )
    print("offline |", CFG["model"], CFG["dtype"], "| 0 requests")


def execute(a):
    mode = a.mode
    need(__debug__, "run without -O")
    need(
        a.execute and 0 < a.budget <= LIMITS[mode],
        "explicit execution and bounded budget required",
    )
    need(
        not a.out.exists() and not a.out.resolve().is_relative_to(adapters.ROOT),
        "new external output directory required",
    )
    if mode in ("search", "baseline"):
        t = TASKS[a.task]
        resources(t)
        if mode == "search":
            groups, reps = plan(a.groups, a.seed)
            print(a.task, groups, reps, flush=True)
            parts = {
                p: data.load(t, "search", p, a.data) for p in data.ACCESS["search"]
            }
    else:
        for t in data.TASKS:
            resources(t)
        books = {t: checkpoints.read(t, getattr(a, t)) for t in data.TASKS}
        if mode == "fork":
            validate = intervention.length_guard(a.tokenizer)
    a.out.mkdir(mode=0o700, parents=True)
    session = Session(a.out, a.budget)
    result = None
    try:
        if mode == "search":
            caps = {k: a.budget for k in ["solve", "gate_solve", "H", "P", "probe"]}
            schedule = search.Schedule(Stage(session, mode, caps, t), parts)
            records = schedule.search(groups, reps)
            checkpoint = checkpoints.freeze(t, records)
            session.put("checkpoint.json", checkpoint)
            result = digest(checkpoint)
        elif mode == "baseline":
            _, doc = evaluation.assess(
                session, t, a.data, "T", {"A": adapters.adapter(t).get_initial_prompt()}
            )
            session.put("T.json", doc["A"]["score"])
        elif mode == "fork":
            intervention.run(session, a.data, books, validate)
        else:
            evaluation.run(session, a.data, books, mode == "versions")
        session.put(
            "complete.json",
            dict(
                mode=mode,
                result=result,
                physical=session.physical,
                logical=session.logical,
                tokens=session.tokens,
                limit=session.limit,
            ),
        )
    finally:
        session.close()


def main(argv=None):
    cli = argparse.ArgumentParser(
        description="Frozen-model prompt rewriting | offline unless --execute"
    )
    sub = cli.add_subparsers(dest="mode")
    p = sub.add_parser(
        "prepare", help="restore exact partitions from local original data"
    )
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    sub.add_parser(
        "check", help="check local resources, optionally validate all data"
    ).add_argument("--data", type=Path)
    for mode in ["plan", *LIMITS]:
        p = sub.add_parser(
            mode,
            help="offline search schedule"
            if mode == "plan"
            else "live only | request ceiling " + str(LIMITS[mode]),
        )
        if mode in ("search", "plan", "baseline"):
            p.add_argument("--task", choices=TASKS, required=True)
            if mode != "baseline":
                p.add_argument(
                    "--groups",
                    choices=["all", *CFG["groups"]],
                    nargs="+",
                    default=["X", "D"],
                )
                p.add_argument(
                    "--seed", choices=["all", *map(str, CFG["repeats"])], default="5"
                )
        else:
            for name in ("sst5", "arc"):
                p.add_argument(
                    "--" + name, required=True, type=Path, help="complete search output"
                )
            if mode == "fork":
                p.add_argument("--tokenizer", required=True, type=Path)
        if mode != "plan":
            for name in ("data", "out"):
                p.add_argument("--" + name, required=True, type=Path)
            p.add_argument("--budget", required=True, type=int)
            p.add_argument("--execute", action="store_true", required=True)
    a = cli.parse_args(argv)
    if not a.mode:
        return cli.print_help()
    if a.mode == "prepare":
        return data.prepare(a.raw, a.data)
    if a.mode == "check":
        return check(a.data)
    if a.mode == "plan":
        resources(TASKS[a.task])
        groups, seeds = plan(a.groups, a.seed)
        print(
            a.task,
            "seeds",
            seeds,
            "rounds",
            dict(groups),
            "| F 64 V 200 G 96 | 0 requests",
        )
        print("R1: X,D share C | D-L,X-G,D-G share X-L | B separate")
        return
    execute(a)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, PermissionError) as exc:
        sys.exit(f"STOP {type(exc).__name__}: {exc}")

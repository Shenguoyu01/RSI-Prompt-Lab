"""Paired accuracy and error accounting on new runs only."""
import numpy as np, statistics, collections, hashlib
import math
from .evaluation import STRATEGIES, REPS, GROUPS, QIDS, require, feedback

LABELS = ["terrible", "bad", "okay", "good", "great"]


def score(t, rows, preds, before=None):
    n = len(rows)
    truth = [r["label"] for r in rows]
    require(n == len(preds) > 0, "shape")
    correct = sum(x == y for x, y in zip(preds, truth))
    invalid = preds.count("INVALID")
    z = dict(
        correct_count=correct,
        sample_count=n,
        accuracy=correct / n,
        invalid_count=invalid,
        invalid_rate=invalid / n,
        macro_f1=None,
    )
    if t == "sst5":
        cols = LABELS + ["INVALID"]
        cnt = collections.Counter(zip(truth, preds))
        matrix = [[cnt[k, l] for l in cols] for k in LABELS]
        f = [2 * cnt[k, k] / max(1, truth.count(k) + preds.count(k)) for k in LABELS]
        z.update(
            class_recall=[cnt[k, k] / max(1, truth.count(k)) for k in LABELS],
            label_order=LABELS,
            prediction_columns=cols,
            class_support=[truth.count(k) for k in LABELS],
            confusion_matrix=matrix,
            macro_f1=math.fsum(f) / 5,
        )
    if before is not None:
        fixed = sum(a != g == b for a, b, g in zip(before, preds, truth, strict=True))
        lost = sum(a == g != b for a, b, g in zip(before, preds, truth))
        delta = correct - sum(a == b for a, b in zip(before, truth))
        require(delta == fixed - lost, "accounting")
        z.update(
            repairs=fixed,
            regressions=lost,
            disagreements=sum(a != b for a, b in zip(before, preds)),
            gain_pp=100 * delta / n,
        )
    return z


PRIMARY_T = {
    "D-X": {"D": 1, "X": -1},
    "D-G vs X-G": {"D-G": 1, "X-G": -1},
    "interaction": {"D-G": 1, "X-G": -1, "D": -1, "X": 1},
}
SECONDARY_T = [
    ("D-L", "X-L"),
    ("B", "A"),
    ("C", "B"),
    ("X", "C"),
    ("D-L", "D"),
    ("D-G", "D-L"),
    ("X-G", "X-L"),
    ("D-G", "D"),
    ("D-G", "B"),
]
PRIMARY_E = [("H4_D-G", "H4_X-G"), ("cross_H4_D-G", "cross_H4_X-G")]
SECONDARY_E = (
    [("H4_D-L", "H4_X-L"), ("H4_D", "H4_X"), ("H4_D-G", "H4_D-L")]
    + [(k, "H0") for k in STRATEGIES[1:]]
    + [("cross_" + k, k) for k in ("H4_D-G", "H4_X-G")]
)


def compare(stage):
    out = dict(PRIMARY_T) if stage == "T" else {}
    for a, b in PRIMARY_E + SECONDARY_E if stage == "E" else SECONDARY_T:
        out[a + " vs " + b] = {a: 1, b: -1}
    return out


def summarise(v):
    a = [float(x) for x in v]
    return dict(
        values=a,
        mean=statistics.mean(a),
        sd=statistics.stdev(a) if len(a) > 1 else None,
        min=min(a),
        max=max(a),
        wins=sum(x > 0 for x in a),
        ties=a.count(0),
        losses=sum(x < 0 for x in a),
        leave_one_out=[statistics.mean(a[:i] + a[i + 1 :]) for i in range(len(a))]
        if len(a) > 1
        else [],
    )


def paired(columns, draws=10000, seed=2026):
    """columns has one row per statistic. Index columns synchronously across all effects."""
    z = np.array(columns, dtype=float)
    require(z.ndim == 2 and np.isfinite(z).all(), "paired matrix")
    n = z.shape[1]
    rng = np.random.default_rng(seed)
    h = hashlib.sha256()
    dist = []
    for i in range(0, draws, 250):
        ix = rng.integers(n, size=(min(draws - i, 250), n))
        h.update(ix.astype("<i8").tobytes())
        # An identical draw of sample IDs is used for every row.
        freq = np.stack([np.bincount(x, minlength=n) for x in ix])
        dist.append(freq @ z.T / n)
    return (
        np.percentile(
            np.concatenate(dist), [2.5, 97.5], axis=0, method="linear"
        ).T.tolist(),
        h.hexdigest(),
    )


def calculate(t, s, rows, doc):
    n = len(rows)
    truth = [x["label"] for x in rows]
    require(len({x["id"] for x in rows}) == n, "unique paired sample IDs")
    e = s == "E"
    groups = STRATEGIES if e else ("A", *GROUPS)
    questions = QIDS if e else ["T"]
    per = {}
    seen = {}
    pred = {}
    logical = []
    for name, z in doc.items():
        labels = z["pred"]
        pred[name] = labels
        seen[name] = np.array(
            [int(a == b) for a, b in zip(labels, truth, strict=True)], dtype=int
        )
        ref = (name if name in QIDS else name.split("/")[1]) if e else "A"
        check = score(t, rows, labels, doc[ref]["pred"])
        require(z["score"] == check, "score")
        record = dict(position=name, **check)
        if t == "arc":
            tags = [feedback.tags(r["question"]) for r in rows]
            record["by_type"] = {
                k: dict(
                    n=sum(k in a for a in tags),
                    correct=sum(int(c) for c, a in zip(seen[name], tags) if k in a),
                )
                for k in feedback.TYPES
            }
        logical.append(record)

    def key(r, g, q):
        return f"{r}/{q}/{g}" if e else "A" if g == "A" else f"{r}/{g}"

    for g in groups:
        per[g] = np.stack(
            [
                [seen[key(r, g, q)] - seen[q if e else "A"] for q in questions]
                for r in REPS
            ]
        )
    measures = {}
    columns = []
    effects = {}
    for g, x in per.items():
        ref = np.stack([seen[q if e else "A"] for q in questions])
        y = x + ref[None, :, :]
        values = y.mean(axis=(1, 2)) * 100
        measures[g] = dict(
            accuracy=summarise(values if g != "A" else values[:1]),
            gain=summarise(x.mean(axis=(1, 2)) * 100 if g != "A" else [0]),
        )
    for name, coeff in compare(s).items():
        x = sum(per[g] * a for g, a in coeff.items())
        means = x.mean(axis=(1, 2)) * 100
        effects[name] = dict(
            weights=coeff,
            **summarise(means),
            by_q=(x.mean(axis=2) * 100).tolist(),
            paired=[],
        )
        columns.append(x.mean(axis=(0, 1)) * 100)
        if len(coeff) == 2:
            a, b = list(coeff)
            for r in REPS:
                for q in questions:
                    left, right = key(r, a, q), key(r, b, q)
                    z = score(t, rows, pred[left], pred[right])
                    effects[name]["paired"].append(
                        dict(
                            repeat=r,
                            q=q,
                            repairs=z["repairs"],
                            regressions=z["regressions"],
                            disagreements=z["disagreements"],
                            different_text=doc[left]["prompt"] != doc[right]["prompt"],
                            shared_physical=doc[left]["src"] == doc[right]["src"],
                        )
                    )
                    require(
                        doc[left]["prompt"] != doc[right]["prompt"]
                        or doc[left]["src"] == doc[right]["src"],
                        "identical endpoint drift",
                    )
    ci, sign = paired(columns)
    for d, x in zip(effects.values(), ci):
        d["ci95"] = x
    return dict(
        task=t,
        stage=s,
        samples=n,
        draws=10000,
        seed=2026,
        draws_sha=sign,
        logical=logical,
        groups=measures,
        contrasts=effects,
    )


LOCAL = GROUPS[2:]


def contrasts(n):
    yield "H0", "Q"
    for g in LOCAL[:n]:
        for j in range(1, 5):
            yield g + str(j), "Q"
            yield g + str(j), g + str(j - 1) if j > 1 else "H0"
        for k in ("H0", g + "1"):
            yield g + "4", k
        if g.startswith("D"):
            for j in range(1, 5):
                yield g + str(j), "X" + g[1:] + str(j)


def evolution(t, rows, doc):
    y = np.array([r["label"] for r in rows])
    require(len(y) == 200 and len(doc) == 378, "version grid")
    idx = [(r, q) for r in REPS for q in QIDS]

    def series(g, j):
        return np.array([doc[f"{r}/{q}/{g}/{j}"]["pred"] for r, q in idx])

    pred = {"Q": np.array([doc[q]["pred"] for _, q in idx]), "H0": series("H0", 0)}
    for g in LOCAL:
        for j in range(1, 5):
            pred[g + str(j)] = series(g, j)
    hits = {k: (v == y).astype(int).reshape(5, 3, 200) for k, v in pred.items()}
    out = []
    columns = []
    for a, b in [(k, None) for k in hits if k != "Q"] + list(contrasts(6)):
        x = hits[a] - hits[b] if b else hits[a]
        effect = dict(
            left=a,
            right=b,
            primary=(a, b) == ("D4", "X4"),
            **summarise(x.sum(axis=(1, 2)) * 100 / 600),
            by_q=(x.sum(axis=2) / 2).tolist(),
            n=3000,
        )
        if b:
            effect.update(
                repairs=int((x > 0).sum()),
                regressions=int((x < 0).sum()),
                disagreements=int((pred[a] != pred[b]).sum()),
            )
        out.append(effect)
        columns.append(x.sum(axis=(0, 1)))
    ix = np.random.default_rng(2026).integers(0, 200, size=(10000, 200), dtype=np.int64)
    weights = np.array([np.bincount(z, minlength=200) for z in ix], dtype=np.float64)
    for d, c in zip(out, columns, strict=True):
        d["ci95"] = np.percentile(
            (weights @ c) / 30, [2.5, 97.5], method="linear"
        ).tolist()
    return dict(task=t, measures=out, logical={k: v["score"] for k, v in doc.items()})

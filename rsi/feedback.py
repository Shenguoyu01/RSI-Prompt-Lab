"""Deterministic feedback for task edits and the fixed P0 gate anchor."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from fractions import Fraction
import re

from .adapters import adapter, norm, require, LABELS, INVALID

# Patterns inspect only the question stem. Negative comparisons can carry both tags.
TAGS = {
    "negation_exception": r"\b(?:not|except|least|never|cannot|without|incorrect|false|unlikely)\b|n['’]t\b",
    "comparison": r"\b(?:than|compared?|comparison|difference|differ(?:s|ent)?|similar|more|less|most|least|higher|lower|greater|smaller|faster|slower|best|largest|smallest)\b",
    "cause_effect": r"\b(?:why|because|cause[sd]?|effect[s]?|leads? to|result[s]?|due to|consequence[s]?|happen[s]?)\b",
    "conditional": r"\b(?:if|unless|when|whenever|assuming|suppose|given that|provided that)\b",
}
TYPES = (*TAGS, "other")


def tags(question):
    stem = norm(question)
    return [name for name, pattern in TAGS.items() if re.search(pattern, stem)] or [
        "other"
    ]


def difference(parent, child, limit=None):
    # Preserve the exact tokenization, whitespace and SequenceMatcher settings.
    a, b = (re.findall(r"\s+|\w+|[^\s\w]", x) for x in (parent, child))
    plus, minus = [], []
    for op, i, j, k, m in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op in ("insert", "replace"):
            plus.append("".join(b[k:m]))
        if op in ("delete", "replace"):
            minus.append("".join(a[i:j]))
    return dict(added_text=" ".join(plus)[:limit], removed_text=" ".join(minus)[:limit])


def history(parent, candidates, enhanced):
    """Explicitly project last round, never its sample rows, identifiers or scores by class."""
    if not candidates:
        return []
    require(
        [c["index"] for c in candidates] == [1, 2],
        "both candidates in index order required",
    )
    entries = []
    for c in candidates:
        status = c["status"]
        require(
            status in {"invalid", "truncated", "unchanged", "changed", "duplicate"},
            "candidate status",
        )
        require(c.get("target", parent) == parent, "candidate parent mismatch")
        count = c["sample_count"]
        require(type(count) is int and count > 0, "evaluation sample count")
        delta = c["delta_correct"]
        require(
            delta is None or (type(delta) is int and abs(delta) <= count), "delta type"
        )
        require(type(c["accepted"]) is bool, "acceptance type")
        diff = difference(parent, c["text"], None if enhanced else 200)
        item = dict(
            candidate_index=c["index"],
            status=status,
            **diff,
            validation_delta_correct=delta,
            validation_sample_count=count,
            accepted=c["accepted"],
        )
        if enhanced:
            for key in ("parent_correct", "repairs", "regressions"):
                value = c.get(key)
                require(
                    (value is None and key != "parent_correct")
                    or (type(value) is int and 0 <= value <= count),
                    "history aggregate",
                )
                item[key] = value
            item.update(
                duplicate=status == "duplicate",
                invalid=status in ("invalid", "truncated"),
            )
        entries.append(item)
    return entries


def _arc_rank(rows, preds):
    support = Counter()
    errors = Counter()
    for row, pred in zip(rows, preds, strict=True):
        for tag in tags(row["question"]):
            support[tag] += 1
            if row["label"] != pred:
                errors[tag] += 1
    order = sorted(
        (t for t in TYPES if support[t]),
        key=lambda t: (-errors[t], -Fraction(errors[t], support[t]), TYPES.index(t)),
    )
    return [
        dict(
            pattern=t,
            support=support[t],
            errors=errors[t],
            error_rate=errors[t] / support[t],
        )
        for t in order
    ]


def _sst_patterns(ev):
    support, matrix = ev["class_support"], ev["confusion_matrix"]
    counts = Counter()
    directions = []
    for i, name in enumerate(LABELS):
        for j, prediction in enumerate((*LABELS, INVALID)):
            n = matrix[i][j]
            if n == 0 or i == j:
                continue
            if j == 5:
                pattern = "invalid_output"
            elif 2 in (i, j):
                pattern = "neutral_boundary"
            elif (i - 2) * (j - 2) < 0:
                pattern = "opposite_polarity"
            else:
                pattern = "intensity_within_polarity"
            counts[pattern] += n
            directions.append(
                dict(
                    gold=name,
                    pred=prediction,
                    errors=n,
                    support=support[i],
                    error_rate=n / support[i],
                    pattern=pattern,
                )
            )
    directions.sort(key=lambda z: -z["errors"])  # stable tie by native label order
    lowest = min(Fraction(matrix[i][i], n) for i, n in enumerate(support) if n)
    weak = [
        LABELS[i]
        for i, n in enumerate(support)
        if n and Fraction(matrix[i][i], n) == lowest
    ]
    patterns = [
        "intensity_within_polarity",
        "opposite_polarity",
        "neutral_boundary",
        "invalid_output",
    ]
    return dict(
        error_directions=directions,
        lowest_recall_classes=weak,
        error_patterns=[
            dict(
                pattern=p,
                errors=counts[p],
                support=ev["sample_count"],
                error_rate=counts[p] / ev["sample_count"],
            )
            for p in sorted(patterns, key=lambda x: -counts[x])
        ],
    )


def diagnostics(task_adapter, rows, preds, enhanced=True):
    ev = task_adapter.score(rows, preds)
    ev.pop("macro_f1")
    if not enhanced:
        ev.pop("invalid_rate")
    elif task_adapter.task_id == "sst5":
        ev.update(_sst_patterns(ev))
    else:
        ev.update(question_type_errors=_arc_rank(rows, preds), overlapping_types=True)
    return ev


def _sst_examples(rows, preds):
    # Round-robin rank within each confusion, then descending count, label order and ID.
    cols = (*LABELS, INVALID)
    errors, right = defaultdict(list), []
    for r, a in sorted(zip(rows, preds, strict=True), key=lambda pair: pair[0]["id"]):
        if a == r["label"]:
            right.append((r, a))
        else:
            errors[LABELS.index(r["label"]), cols.index(a)].append((r, a))
    order = sorted(errors, key=lambda k: (-len(errors[k]), *k))
    bad = [errors[k][rank] for rank in range(3) for k in order if rank < len(errors[k])]
    related = list(dict.fromkeys(LABELS[i] for k in order[:3] for i in k if i < 5))
    priority = list(dict.fromkeys(related + list(LABELS)))
    right.sort(key=lambda x: (priority.index(x[0]["label"]), x[0]["id"]))
    top = right[:1]
    if len(right) > 1:
        top.append(
            next((z for z in right if z[0]["label"] != right[0][0]["label"]), right[1])
        )

    def excerpt(x):
        return dict(gold=x[0]["label"], pred=x[1], review=x[0]["review"][:280])

    return list(map(excerpt, bad[:3])), list(map(excerpt, top))


def _arc_examples(rows, preds, enhanced):
    order = [x["pattern"] for x in _arc_rank(rows, preds)] if enhanced else []
    ranked = sorted(zip(rows, preds, strict=True), key=lambda x: x[0]["id"])

    def select(correct, limit):
        pool = [(r, a) for r, a in ranked if (r["label"] == a) == correct]
        block = []
        while pool and len(block) < limit:
            if not order:
                return pool[:limit]
            for tag in order:
                match = next(
                    (pair for pair in pool if tag in tags(pair[0]["question"])), None
                )
                if match is not None:
                    block.append(match)
                    pool.remove(match)
                    if len(block) == limit:
                        break
        return block

    def excerpt(pair):
        row, pred = pair
        labels, bodies = row["choices"]["label"], row["choices"]["text"]
        item = dict(
            question=row["question"][:280],
            choices=[s[: max(1, 320 // len(labels))] for s in bodies],
            gold=bodies[labels.index(row["label"])][:96],
            pred=INVALID if pred == INVALID else bodies[labels.index(pred)][:96],
        )
        if enhanced:
            item["patterns"] = tags(row["question"])
        return item

    return [excerpt(x) for x in select(False, 3)], [excerpt(x) for x in select(True, 2)]


def examples(task_adapter, rows, preds, enhanced=True):
    if task_adapter.task_id == "sst5":
        bad, good = _sst_examples(rows, preds)
    else:
        bad, good = _arc_examples(rows, preds, enhanced)
    if enhanced:
        for i, item in enumerate([*bad, *good], 1):
            item["evidence_id"] = f"E{i:02d}"
    return dict(error_examples=bad, correct_examples=good)


def build(task, rows, preds, history, enhanced):
    """Inputs are the authorized feedback partition and the previous projected edit pair."""
    require(
        all(row.get("partition", "F") in {"F", "Fq"} for row in rows),
        "unauthorized feedback source",
    )
    a = adapter(task)
    evaluation = a.build_diagnostics(rows, preds, enhanced)
    return dict(
        current_evaluation=evaluation,
        **a.build_examples(rows, preds, enhanced),
        previous_edits=history if history is not None else [],
    )

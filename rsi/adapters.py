"""Task interfaces. Task labels never enter the solver message builder."""
from __future__ import annotations

import json
import unicodedata
from abc import ABC, abstractmethod
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("terrible", "bad", "okay", "good", "great")
INVALID = "INVALID"


def prompt(name):
    if name not in {
        "H0",
        "P0",
        "classify",
        "edit",
        "arc_P0",
        "arc_solve",
        "arc_edit",
        "active",
        "local",
        "conservative",
        "alternative",
        "independent",
    }:
        raise PermissionError("unknown or restricted template")
    return (
        (ROOT / "prompts" / (name + ".txt"))
        .read_text(encoding="utf8")
        .removesuffix("\n")
    )


def msg(system, body):
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False),
        },
    ]


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


class TaskAdapter(ABC):
    task_id: str
    _initial: str
    _solver: str
    _description: str

    def load_data(self, stage, part, root):
        from .data import load

        return load(self.task_id, stage, part, root)

    def get_task_description(self):
        return self._description

    def get_initial_prompt(self):
        return prompt(self._initial)

    @abstractmethod
    def validate_example(self, row):
        ...

    @abstractmethod
    def canonicalize(self, row):
        ...

    @abstractmethod
    def _input(self, row):
        ...

    @abstractmethod
    def parse_prediction(self, text, row):
        ...

    @abstractmethod
    def protected_fields(self):
        ...

    def render_solver_messages(self, p, row):
        self.validate_example(row)
        require(nonempty(p) and len(p) <= 1000, "bad task instruction")
        return msg(prompt(self._solver).replace("{P}", p), self._input(row))

    def score(self, rows, preds):
        require(len(rows) > 0 and len(rows) == len(preds), "unaligned predictions")
        for row, pred in zip(rows, preds, strict=True):
            self.validate_example(row)
            require(
                pred == INVALID or self.parse_prediction(pred, row) == pred,
                "unparsed prediction",
            )
        require(len({row["id"] for row in rows}) == len(rows), "duplicate example")
        n = len(rows)
        correct = sum(r["label"] == a for r, a in zip(rows, preds, strict=True))
        invalid = sum(a == INVALID for a in preds)
        return dict(
            sample_count=n,
            correct_count=correct,
            accuracy=correct / n,
            invalid_count=invalid,
            invalid_rate=invalid / n,
            macro_f1=None,
        )

    def build_diagnostics(self, rows, preds, enhanced=True):
        from .feedback import diagnostics

        return diagnostics(self, rows, preds, enhanced)

    def build_examples(self, rows, preds, enhanced=True):
        from .feedback import examples

        return examples(self, rows, preds, enhanced)

    def validate_instruction(self, text, *, actor="", feedback=None, enhanced=True):
        from .policy import check_body

        try:
            check_body(text, "P", actor, feedback or {}, enhanced)
        except (ValueError, UnicodeError):
            return False
        return True


class SST5Adapter(TaskAdapter):
    task_id = "sst5"
    _initial, _solver = "P0", "classify"
    _description = "Preserve the five-class movie review classification task."

    def validate_example(self, row):
        require(
            nonempty(row.get("id"))
            and nonempty(row.get("review"))
            and row.get("label") in LABELS,
            "invalid SST-5 example",
        )
        return True

    def _input(self, row):
        return {"review": row["review"]}

    def protected_fields(self):
        return ("id", "label", "review", "label_order", "output_protocol")

    def canonicalize(self, row):
        self.validate_example(row)
        return norm(row["review"])

    def parse_prediction(self, text, row):
        value = text.strip().lower() if isinstance(text, str) else ""
        return value if value in LABELS else INVALID

    def score(self, rows, preds):
        result = super().score(rows, preds)
        cols = (*LABELS, INVALID)
        matrix = [[0] * 6 for _ in LABELS]
        for r, value in zip(rows, preds, strict=True):
            matrix[LABELS.index(r["label"])][cols.index(value)] += 1
        support = list(map(sum, matrix))
        hit = [v[i] for i, v in enumerate(matrix)]
        recall = [tp / n if n else 0.0 for tp, n in zip(hit, support)]
        f1 = [
            2 * tp / max(1, support[i] + sum(row[i] for row in matrix))
            for i, tp in enumerate(hit)
        ]
        result.update(
            label_order=list(LABELS),
            prediction_columns=list(cols),
            class_support=support,
            class_recall=recall,
            confusion_matrix=matrix,
            macro_f1=fsum(f1) / 5,
        )
        return result


class ARCChallengeAdapter(TaskAdapter):
    task_id = "arc"
    _initial, _solver = "arc_P0", "arc_solve"
    _description = "Preserve the single-answer multiple-choice science task."

    def validate_example(self, row):
        require(
            nonempty(row.get("id")) and nonempty(row.get("question")),
            "invalid science example",
        )
        choices = row.get("choices")
        require(isinstance(choices, dict), "invalid choices")
        keys, bodies = choices.get("label"), choices.get("text")
        require(
            isinstance(keys, list)
            and isinstance(bodies, list)
            and len(keys) == len(bodies)
            and len(keys) >= 2
            and all(nonempty(x) and x == x.strip() and x != INVALID for x in keys)
            and all(nonempty(t) for t in bodies),
            "invalid options",
        )
        require(
            len(keys) == len(set(keys)) and row.get("label") in keys,
            "unmapped or ambiguous answer",
        )
        return True

    def _input(self, row):
        options = {key: list(row["choices"][key]) for key in ("label", "text")}
        return {"question": row["question"], "choices": options}

    def protected_fields(self):
        return (
            "id",
            "label",
            "answerKey",
            "question",
            "choices.label",
            "choices.text",
            "choice_order",
            "output_protocol",
        )

    def canonicalize(self, row):
        self.validate_example(row)
        return (
            norm(row["question"]),
            tuple(sorted(norm(s) for s in row["choices"]["text"])),
        )

    def parse_prediction(self, text, row):
        value = text.strip() if isinstance(text, str) else ""
        return value if value in row["choices"]["label"] else INVALID


def adapter(task):
    if task == "sst5":
        return SST5Adapter()
    if task == "arc":
        return ARCChallengeAdapter()
    raise ValueError("unsupported task")

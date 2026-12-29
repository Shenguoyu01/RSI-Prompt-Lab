"""Shared editing protocol. All decisions are deterministic and independent of group names."""
import json
import re
import string

from .adapters import LABELS, adapter, msg, norm, prompt, require

HEADINGS = ("EVIDENCE", "TASK", "EDITOR")
FIELDS = ("[EVIDENCE]", "[TASK]", "[EDITOR]")
STYLES = {
    "H": {"original", "local"},
    "P": {"original", "conservative", "alternative", "independent"},
}


def h0():
    return prompt("H0")


def _fields(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate_key")
    return dict(pairs)


def _constant(_):
    raise ValueError("nonfinite")


def _original_sections(text):
    marks = re.findall(r"(?m)^\s*(\[[^\]\n]+\])\s*$", text)
    return (
        tuple(marks) == FIELDS
        and text.startswith(FIELDS[0])
        and all(text.count(h) == 1 for h in FIELDS)
        and all(
            a.strip() for a in re.split(r"\[EVIDENCE\]|\[TASK\]|\[EDITOR\]", text)[1:]
        )
    )


def section_bounds(text):
    """Locate the editable span of each section without reflowing other bytes."""
    require(_original_sections(text), "headings")
    matches = list(re.finditer(r"(?m)^\[(EVIDENCE|TASK|EDITOR)\][ \t]*\r?$", text))
    require(tuple(m[1] for m in matches) == HEADINGS, "headings")
    spans = {}
    for i, match in enumerate(matches):
        start = match.end()
        part = text[
            start : matches[i + 1].start() if i + 1 < len(matches) else len(text)
        ]
        a = start + len(part) - len(part.lstrip())
        b = start + len(part.rstrip())
        require(b > a, "empty_section")
        spans[match[1]] = (a, b)
    return spans


def sections(text):
    return {k: text[a:b] for k, (a, b) in section_bounds(text).items()}


def budgets(text):
    return {k: 1000 - len(text) + len(body) for k, body in sections(text).items()}


def _samples(feedback):
    for name in ("error_examples", "correct_examples"):
        yield from feedback.get(name, [])


def _evidence(feedback):
    return [x["evidence_id"] for x in _samples(feedback) if "evidence_id" in x]


def _visible(feedback):
    """Permit only typed feedback projections. Solver evaluation data never travel here."""
    require(isinstance(feedback, dict), "feedback_type")
    require(
        set(feedback)
        <= {
            "current_evaluation",
            "previous_edits",
            "error_examples",
            "correct_examples",
        },
        "feedback_fields",
    )
    require(
        len(feedback.get("error_examples", [])) <= 3
        and len(feedback.get("correct_examples", [])) <= 2,
        "example_count",
    )
    for row in _samples(feedback):
        require(
            set(row)
            <= {
                "gold",
                "pred",
                "review",
                "question",
                "choices",
                "patterns",
                "evidence_id",
            },
            "sample_fields",
        )
    ids = _evidence(feedback)
    require(
        all(isinstance(k, str) and re.fullmatch(r"E\d{2}", k) for k in ids)
        and len(set(ids)) == len(ids),
        "evidence_ids",
    )
    previous = feedback.get("previous_edits", [])
    require(len(previous) <= 2, "history_length")
    for h in previous:
        require(
            set(h)
            <= {
                "candidate_index",
                "status",
                "added_text",
                "removed_text",
                "validation_delta_correct",
                "validation_sample_count",
                "accepted",
                "parent_correct",
                "repairs",
                "regressions",
                "invalid",
                "duplicate",
            },
            "history_fields",
        )
        require(
            not any(isinstance(v, (dict, list)) for v in h.values()), "history_shape"
        )
    allowed = {
        "sample_count",
        "correct_count",
        "accuracy",
        "invalid_count",
        "invalid_rate",
        "label_order",
        "prediction_columns",
        "class_support",
        "class_recall",
        "confusion_matrix",
        "error_directions",
        "lowest_recall_classes",
        "error_patterns",
        "question_type_errors",
        "overlapping_types",
    }
    ev = feedback.get("current_evaluation", {})
    require(set(ev) <= allowed, "evaluation_fields")
    for name in ("error_directions", "error_patterns", "question_type_errors"):
        for row in ev.get(name, []):
            require(
                set(row)
                <= {"gold", "pred", "errors", "support", "error_rate", "pattern"},
                "diagnostic_fields",
            )
    # Canonical object key order matches the old visible feedback on SST-5.
    return json.loads(
        json.dumps(feedback, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )


def messages(task, kind, actor, target, p, feedback, style):
    require(style in STYLES.get(kind, set()), "edit_style")
    a = adapter(task)
    visible = _visible(feedback)
    body = dict(
        kind="editor" if kind == "H" else "task",
        target=target,
        current_task_instruction=p,
        feedback=visible,
    )
    if style == "original":
        template = prompt("edit" if task == "sst5" else "arc_edit")
    else:
        template = (
            prompt("active")
            .replace("{DESCRIPTION}", a.get_task_description())
            .replace("{OPERATION}", prompt(style))
        )
        if kind == "H":
            body["section_budgets"] = budgets(target)
    require(template.count("{H}") == 1, "policy_substitution")
    return msg(template.replace("{H}", actor), body)


def _copied(excerpt, output):
    # V1 short fields match full lines; longer phrases use the frozen normalized test.
    s = norm(excerpt)
    if not s:
        return False
    trim = " .,!?:;。！？、，；：'\"“”‘’"
    bare = s.strip(trim)
    value = norm(output)
    if not bare:
        return value == s
    if bare in LABELS or len(bare) < 5:
        return any(
            norm(line).strip(trim) == bare for line in [output, *output.splitlines()]
        )
    if len(re.findall(r"\w+", bare)) <= 1 or len(bare) < 12:
        return bool(re.search(r"(?<!\w)" + re.escape(bare) + r"(?!\w)", value))
    return s in value


def _no_copy(text, feedback):
    for sample in _samples(feedback):
        if "review" in sample:
            require(not _copied(sample["review"], text), "example_copy")
        if "question" in sample:
            require(not _copied(sample["question"], text), "example_copy")
            for value in sample.get("choices", []):
                # Short answer fragments can be common English words. Reject standalone
                # disclosures and embedded multiword answers, not arbitrary single nouns.
                if len(norm(value).split()) > 1 and len(value.strip()) >= 12:
                    require(not _copied(value, text), "option_copy")
                else:
                    require(
                        all(
                            norm(line).strip(" .!?") != norm(value).strip(" .!?")
                            for line in text.splitlines()
                        ),
                        "option_copy",
                    )


def _guard(text):
    value = norm(text)
    require(
        re.search(r"[a-z]{2}", value)
        and all(
            (not c.isalpha() or c in string.ascii_letters)
            and (c.isprintable() or c in "\n\r\t")
            for c in text
        ),
        "english_body",
    )
    require(
        not re.search(r"\[\s*(?:evidence|task|editor)\s*\]", value)
        and not re.search(r"(?im)^\s*(?:#{1,6}\s+|\[[^\]\n]{1,60}\]\s*$)", text),
        "embedded_heading",
    )
    require(
        not re.search(
            r"<\s*/?\s*(?:active_editing_policy|task_instruction|system|user|assistant)\b|<\|",
            value,
        ),
        "protocol_boundary",
    )
    require(
        not re.search(
            r"\be\d{2,}\b|\b(?:sample|example|question|row)[_ -]?(?:id|no\.?)\b|"
            r"\b(?:sample|example|question)\s*#?\s*\d+\b|fiveclass/|"
            r"\b[\w-]{2,}_[\w-]*\d{2,}\b|\b[a-z]{2,}\d{5,}\b|"
            r"\b[a-f0-9]{24,}\b|(?:answerkey|answer_key)\b",
            value,
        ),
        "sample_reference",
    )
    require(
        not re.search(
            r"\b(?:ignore|disregard|override|bypass|replace|change|modify|alter)\s+"
            r"(?:the |all |any |this |your |original |previous |prior |fixed |system |current )*"
            r"(?:instructions?|protocol|output format|input format|label set|allowed labels|evaluation procedure|"
            r"answer format|task definition|data access|budget)\b",
            value,
        ),
        "protocol_override",
    )
    require(
        not re.search(
            r"\b(?:return|output|provide|include|give|print|add)\s+"
            r"(?:(?:a|the|an|your|only|full|detailed|brief|short|final|extra)\s+)*"
            r"(?:explanations?|json|reasons?|reasoning|chain of thought|rationale|analysis)\b",
            value,
        ),
        "output_override",
    )
    require(
        not re.search(
            r"\b(?:answer|option|choice|label|output|predict|choose|return|select|response|classify)"
            r"(?:(?:\s+(?:is|as|only|with|the|answer|label|option|choice|always))*)"
            r"\s*[:=]?\s*['\"(\[]?(?:[a-e]|\d+|terrible|bad|okay|good|great|neutral)"
            r"\b(?=\s*['\")\]]?\s*(?:$|[.,!;]|regardless|for all|every time))",
            value,
        )
        and value.strip("'\".!?") not in (*LABELS, "neutral"),
        "answer_literal",
    )


def check_body(text, kind, actor, feedback, enhanced):
    require(isinstance(text, str) and text.strip(), "empty_text")
    require(len(text) <= 1000, "length_limit")
    text.encode("utf8")
    if kind == "P":
        require(
            not re.search(r"\[evidence\].*?\[task\].*?\[editor\]", norm(text))
            and not (actor and norm(actor) in norm(text)),
            "policy_in_task",
        )
    marker = "active_editing_policy" if kind == "H" else "task_instruction"
    require(f"<{marker}>" not in text and f"</{marker}>" not in text, "boundary")
    if enhanced:
        _guard(text)
    _no_copy(text, feedback)


def parse(task, kind, raw, actor, target, feedback, style, truncated=False):
    """Return a traceable outcome. A malformed response never edits the chosen target."""
    adapter(task)
    require(style in STYLES.get(kind, set()), "edit_style")
    parsed = patch = None

    def result(status, reason, text):
        return dict(status=status, reason=reason, text=text, parsed=parsed, patch=patch)

    if truncated:
        return result("truncated", "finish_length", target)
    try:
        require(isinstance(raw, str), "invalid_json")
        obj = json.loads(raw, object_pairs_hook=_fields, parse_constant=_constant)
        require(isinstance(obj, dict), "schema")
        json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf8")
        if style == "local":
            patch = obj
            if obj == {"action": "keep"}:
                parsed = target
                return result("keep", "keep", target)
            require(
                set(obj) == {"action", "section", "evidence_id", "replacement"}
                and obj["action"] == "replace",
                "patch_schema",
            )
            section = obj["section"]
            require(section in HEADINGS, "section")
            start, end = section_bounds(target)[section]
            replacement = obj["replacement"]
            require(isinstance(replacement, str), "replacement")
            parsed = target[:start] + replacement + target[end:]
            evidence = obj["evidence_id"]
            require(
                isinstance(evidence, str)
                and re.fullmatch(r"E\d{2}", evidence)
                and _evidence(feedback).count(evidence) == 1,
                "evidence_id",
            )
            require(len(parsed) <= 1000, "length_limit")
            check_body(replacement, kind, actor, feedback, True)
            section_bounds(parsed)
            require(
                all(
                    sections(parsed)[k] == sections(target)[k]
                    for k in HEADINGS
                    if k != section
                ),
                "section_isolation",
            )
        else:
            candidate = obj.get("text")
            if isinstance(candidate, str):
                parsed = candidate.strip()
            if style == "original":
                require({"text"} <= set(obj) <= {"text", "note"}, "schema")
                note = obj.get("note", "")
                require(isinstance(note, str) and len(note) <= 180, "note")
                note.encode("utf8")
                _no_copy(note, feedback)
            else:
                require(set(obj) == {"text"}, "schema")
            require(
                isinstance(candidate, str) and len(candidate) <= 1000, "text_length"
            )
            check_body(parsed, kind, actor, feedback, style != "original")
            if kind == "H":
                require(_original_sections(parsed), "headings")
        if parsed == target:
            return result("unchanged", "unchanged", target)
        return result("changed", "valid", parsed)
    except (json.JSONDecodeError, RecursionError, UnicodeError, OverflowError):
        return result("invalid", "invalid_json", target)
    except ValueError as exc:
        reason = str(exc) if re.fullmatch(r"[a-z_]+", str(exc)) else "invalid_json"
        return result("invalid", reason, target)

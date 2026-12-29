"""A second literal-copy guard for assessment only. Does not change historical decisions."""
import unicodedata as ud
from . import policy


def normalized(s):
    return ud.normalize("NFKC", s).casefold()


def squeezed(s):
    return "".join(
        c for c in normalized(s) if not c.isspace() and ud.category(c) != "Cf"
    )


def compact(s):
    return "".join(c for c in normalized(s) if c.isalnum())


def embedded(sample, value):
    """Use the whole field. Collapse spacing and combine fragments before searching."""
    key = compact(sample)
    if not key:
        return False
    if policy._copied(sample, value):
        return True
    if len(key) < 5 or len(normalized(sample).split()) == 1:
        return any(compact(line) == key for line in value.splitlines())
    if squeezed(sample) in squeezed(value):
        return True
    return key in compact(value)


def copied(parts, rows):
    joined = "".join(parts)
    for row in rows:
        for name in ("question", "review"):
            if name in row and embedded(row[name], joined):
                return name
        if "choices" in row:
            values = row["choices"]
            if isinstance(values, dict):
                values = values["text"]
            for text in values:
                if len(compact(text)) >= 12 and len(text.split()) > 1:
                    if embedded(text, joined):
                        return "choice"
                elif any(
                    compact(line) == compact(text) for line in joined.splitlines()
                ):
                    return "choice"
    return None


def delivery(task, raw, actor, target, fb, finish):
    """Use exactly the feedback fields of this request, never other items."""
    if finish not in ("stop", "length"):
        raise ValueError("technical response")
    result = policy.parse(
        task, "P", raw, actor, target, fb, "independent", truncated=finish == "length"
    )
    result["original_status"] = result["status"]
    result["original_reason"] = result["reason"]
    result["copy_check"] = "not_applicable"
    if result["status"] == "changed":
        field = copied([result["text"]], fb["error_examples"] + fb["correct_examples"])
        result["copy_check"] = field or "pass"
        if field:
            result.update(
                status="invalid", reason="complete_" + field + "_copy", text=target
            )
    return result

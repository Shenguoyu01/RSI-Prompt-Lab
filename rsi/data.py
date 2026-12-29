"""Select recorded members in order. No random split or download."""
from pathlib import Path
import json, hashlib, re, unicodedata
from .adapters import ROOT, LABELS, require

SIZES = dict(F=64, V=200, G=96, Fq=48, E=200, T=600)
TASKS = ("sst5", "arc")
NAMES = dict(sst5="sst5", arc="arc_challenge")
ACCESS = dict(
    search=("F", "V", "G"),
    delivery=("Fq",),
    E=("E",),
    T=("T",),
    gate=("G",),
    baseline=("T",),
)


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def dump(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(dump(value))


def validate(task, row):
    """Check row shape and original answer identity. Never print the row on failure."""
    require(task in TASKS and type(row) is dict, "invalid task or example")
    fields = {"id", "label"} | (
        {"review"} if task == "sst5" else {"question", "choices"}
    )
    require(set(row) == fields, "unexpected example fields")
    for key in fields - {"choices"}:
        require(type(row[key]) is str and normalize(row[key]), "missing text")
    if task == "sst5":
        require(row["label"] in LABELS, "invalid SST label")
    else:
        c = row["choices"]
        require(type(c) is dict and set(c) == {"text", "label"}, "malformed choices")
        ids, texts = c["label"], c["text"]
        require(
            type(ids) is list and type(texts) is list and len(ids) == len(texts) >= 2,
            "invalid number of choices",
        )
        require(
            all(type(z) is str and re.fullmatch(r"[A-Za-z0-9]+", z) for z in ids),
            "invalid option identifier",
        )
        require(
            len(set(ids)) == len(ids) and ids.count(row["label"]) == 1,
            "ambiguous or unknown answer",
        )
        require(all(type(z) is str and normalize(z) for z in texts), "empty choice")
    return True


def prompt_text(task, row):
    return row["review" if task == "sst5" else "question"]


def identity(task, rows):
    """Bind original values, canonicalized text, gold, and original option order."""
    require(task in TASKS and type(rows) is list and rows, "empty or unknown partition")
    for r in rows:
        validate(task, r)
    keys, raw, normalized = [], [], []
    for r in rows:
        text = prompt_text(task, r)
        raw.append(text)
        normalized.append(normalize(text))
        choices = r.get("choices", {})
        options = [
            (k, v, normalize(v))
            for k, v in zip(
                choices.get("label", []), choices.get("text", []), strict=True
            )
        ]
        keys.append((task, r["id"], text, normalize(text), options, r["label"]))
    require(
        len(rows)
        == len({x["id"] for x in rows})
        == len(set(raw))
        == len(set(normalized)),
        "repeated id, text or normalized text",
    )
    return dict(count=len(rows), members=digest(sorted(keys)), order=digest(keys))


def parse_sst(line):
    """Stack parser, ASCII grammar whitespace only. Decode PTB leaves, retain NBSP."""
    spaces = " \n\r\t\v\f"
    ptb = dict(zip(["-LRB-", "-RRB-", "-LSB-", "-RSB-", "-LCB-", "-RCB-"], "()[]{}"))
    i, stack, leaves, root = 0, [], [], None
    while i < len(line):
        c = line[i]
        if c in spaces:
            i += 1
        elif c == "(":
            require(
                (not stack and root is None) or (stack and stack[-1] != "leaf"),
                "invalid root",
            )
            if stack:
                stack[-1] = "tree"
            i += 1
            while i < len(line) and line[i] in spaces:
                i += 1
            require(
                i + 1 < len(line)
                and line[i] in "01234"
                and line[i + 1] in spaces + "(",
                "invalid tree label",
            )
            if root is None:
                root = LABELS[int(line[i])]
            stack.append("start")
            i += 1
        elif c == ")":
            require(stack and stack.pop() != "start", "invalid node")
            i += 1
        else:
            require(stack and stack[-1] == "start", "multiple leaves")
            stack[-1] = "leaf"
            tok = []
            while i < len(line) and line[i] not in spaces + "()":
                if line[i] == "\\":
                    require(i + 1 < len(line), "dangling escape")
                    if line[i + 1] in "()\\/*":
                        i += 1
                tok.append(line[i])
                i += 1
            token = "".join(tok)
            leaves.append(ptb.get(token, token))
    require(root and leaves and not stack, "incomplete tree")
    return root, " ".join(leaves)


def arc_record(example):
    require(
        type(example) is dict
        and set(example) == {"id", "question", "choices", "answerKey"},
        "ARC source schema changed",
    )
    row = dict(
        id=example["id"],
        question=example["question"],
        choices=example["choices"],
        label=example["answerKey"],
    )
    validate("arc", row)
    return row


def index(task):
    spec = json.loads((ROOT / "data" / NAMES[task] / "members.json").read_bytes())
    parts = spec["parts"]
    require(set(parts) == set(SIZES), "partition names")
    ids = set()
    for name, n in SIZES.items():
        group = parts[name]
        pool = (
            {"V": "validation", "T": "test"}.get(name, "train")
            if task == "arc"
            else "train"
        )
        require(
            group["pool"] == pool
            and len(group["ids"]) == len(set(group["ids"])) == n
            and not ids.intersection(group["ids"]),
            "invalid member list",
        )
        ids.update(group["ids"])
    return spec


def validate_part(task, part, rows):
    spec = index(task)["parts"][part]
    require([r["id"] for r in rows] == spec["ids"], "wrong partition or order")
    require(
        identity(task, rows)["order"] == spec["order"],
        "content, options or labels differ",
    )
    return rows


def load(task, stage, part, root):
    if task not in TASKS or stage not in ACCESS or part not in ACCESS[stage]:
        raise PermissionError("partition denied")
    path = Path(root) / NAMES[task] / (part + ".json")
    require(
        path.is_file()
        and not path.is_symlink()
        and not path.parent.is_symlink()
        and path.resolve() == Path(root).resolve() / NAMES[task] / path.name,
        "missing data: run prepare first",
    )
    return validate_part(task, part, json.loads(path.read_bytes()))


def restore(task, raw):
    spec = index(task)
    src = spec["source"]
    raw = Path(raw)

    def source(record):
        p = raw / record["path"]
        require(
            p.is_file() and sha(p.read_bytes()) == record["sha256"],
            "wrong or missing input: " + record["path"],
        )
        return p

    if task == "sst5":
        lines = source(src).read_text(encoding="utf8").splitlines()

        def select(pool, key):
            i = int(key.split(":")[1])
            require(
                key == f"fiveclass/train.txt:{i:06d}" and 1 <= i <= len(lines),
                "line number",
            )
            label, text = parse_sst(lines[i - 1])
            return dict(id=key, label=label, review=text)

    else:
        import pyarrow.parquet as pq

        pools = {}
        for split, f in src["files"].items():
            records = pq.ParquetFile(source(f)).read().to_pylist()
            pools[split] = {x["id"]: arc_record(x) for x in records}

        def select(pool, key):
            return pools[pool][key]

    parts = {
        k: validate_part(task, k, [select(v["pool"], key) for key in v["ids"]])
        for k, v in spec["parts"].items()
    }
    identity(task, sum(parts.values(), []))
    return parts


def prepare(raw, dest):
    dest = Path(dest)
    require(
        not dest.exists() and not dest.resolve().is_relative_to(ROOT),
        "use a new directory outside project",
    )
    all_parts = {t: restore(t, raw) for t in TASKS}
    dest.mkdir(mode=0o700, parents=True)
    for t, parts in all_parts.items():
        folder = dest / NAMES[t]
        folder.mkdir()
        for part, rows in parts.items():
            (folder / (part + ".json")).write_bytes(dump(rows) + b"\n")
        print(NAMES[t], sum(map(len, parts.values())), "rows restored")

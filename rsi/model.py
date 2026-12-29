"""Request construction, transport and stage-local accounting."""
from collections import Counter
from concurrent.futures import Future
import os, json, threading, http.client, hashlib
from concurrent.futures import ThreadPoolExecutor
from .adapters import ROOT

CFG = json.loads((ROOT / "config/experiment.json").read_bytes())


def need(condition, reason="invariant"):
    if not condition:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def seed(task, stage, stream):
    # This namespace is a literal part of the random stream.
    return (
        int(digest([CFG["seed_namespace"], task, stage, stream])[:8], 16) & 0x7FFFFFFF
    )


def payload(task, stage, kind, messages, stream):
    solver = kind in ("solve", "gate_solve")
    return dict(
        model=CFG["model"],
        messages=messages,
        seed=seed(task, stage, ["solve", messages] if solver else stream),
        **CFG["task" if solver else "edit"],
    )


def verify_reply(d, limit):
    need(
        isinstance(d, dict)
        and d["id"]
        and d["model"] == CFG["model"]
        and len(d["choices"]) == 1,
        "response identity",
    )
    c = d["choices"][0]
    u = d["usage"]
    need(
        c["index"] == 0
        and c["finish_reason"] in ("stop", "length")
        and c["message"]["role"] == "assistant"
        and isinstance(c["message"]["content"], str),
        "choice",
    )
    a, b, total = (u[k] for k in ["prompt_tokens", "completion_tokens", "total_tokens"])
    need(
        all(type(x) == int for x in [a, b, total])
        and a > 0
        and 0 <= b <= limit
        and a + b == total
        and a + limit <= 8192,
        "usage/context",
    )
    return c["message"]["content"], c["finish_reason"]


class Transient(Exception):
    pass


class LocalModel:
    real = True

    def __init__(self):
        self.secret = os.environ.pop("RSI_API_KEY")
        need(0 < int(os.environ["RSI_PORT"]) < 65536, "port")
        need(self.secret, "credential")
        self.local = threading.local()

    def exchange(self, wire, slot, role):
        conn = getattr(self.local, "conn", None)
        if not conn:
            conn = http.client.HTTPConnection(
                "127.0.0.1", int(os.environ["RSI_PORT"]), timeout=CFG["timeout"]
            )
            self.local.conn = conn
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                encode(wire).encode(),
                {
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + self.secret,
                },
            )
            response = conn.getresponse()
            data = response.read()
            if response.status in (429, 502, 503, 504):
                raise Transient(response.status)
            need(response.status == 200, "status " + str(response.status))
            return json.loads(data)
        except BaseException:
            conn.close()
            self.local.conn = None
            raise


class Session:
    """One isolated run. Reserve before sending; retries consume the same budget."""

    def __init__(self, folder, limit):
        self.folder = folder
        self.limit = limit
        self.backend = LocalModel()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.physical = 0
        self.logical = 0
        self.ids = set()
        self.tokens = 0
        self.validate = None
        self.pools = {
            k: ThreadPoolExecutor(v)
            for k, v in [
                ("solve", CFG["concurrency"]["task"]),
                ("edit", CFG["concurrency"]["edit"]),
            ]
        }

    def close(self):
        for pool in self.pools.values():
            pool.shutdown(cancel_futures=True)

    def put(self, name, value):
        dst = self.folder / name
        need(not dst.exists(), "existing checkpoint")
        tmp = dst.with_suffix(".tmp")
        with tmp.open("x", encoding="utf8") as f:
            f.write(
                json.dumps(
                    value,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=lambda x: x.item(),
                )
            )
            f.flush()
            os.fsync(f.fileno())
        tmp.rename(dst)

    def send(self, stage, slot, role, w):
        expected = self.validate(role, w) if self.validate else None
        retries = CFG["retries"] if stage.name == "search" else 0
        for attempt in range(retries + 1):
            with self.lock:
                need(
                    not self.stop.is_set() and not (self.folder / "STOP").exists(),
                    "stopped",
                )
                need(
                    self.physical < self.limit and stage.count[role] < stage.caps[role],
                    "budget reached",
                )
                self.physical += 1
                stage.count[role] += 1
                sid = self.physical
                with (self.folder / "requests.jsonl").open("a", encoding="utf8") as f:
                    f.write(
                        encode(
                            dict(
                                id=sid,
                                stage=stage.name,
                                role=role,
                                slot=slot,
                                wire=digest(w),
                            )
                        )
                        + "\n"
                    )
            try:
                obj = self.backend.exchange(w, slot, role)
                verify_reply(obj, w["max_tokens"])
                if expected:
                    need(
                        expected == obj["usage"]["prompt_tokens"], "chat template drift"
                    )
                with self.lock:
                    need(obj["id"] not in self.ids, "duplicate response id")
                    self.ids.add(obj["id"])
                    self.tokens += obj["usage"]["total_tokens"]
                    with (self.folder / "completed.jsonl").open(
                        "a", encoding="utf8"
                    ) as f:
                        f.write(
                            encode(
                                dict(
                                    id=sid,
                                    tokens=obj["usage"]["total_tokens"],
                                    finish=obj["choices"][0]["finish_reason"],
                                )
                            )
                            + "\n"
                        )
                return sid, obj
            except Transient:
                if attempt == retries:
                    self.stop.set()
                    raise
            except BaseException:
                self.stop.set()
                raise


class Stage:
    def __init__(self, session, name, caps, task=None):
        self.session = session
        self.name = self.stage = name
        self.task = task
        self.caps = caps
        self.count = Counter()
        self.cache = {}
        self.slots = {}

    def parallel(self, kind, fn, items):
        try:
            return list(self.session.pools[kind].map(fn, items))
        except BaseException:
            self.session.stop.set()
            raise

    def fetch(self, slot, role, w, scope):
        key = digest([role, scope, w])
        with self.session.lock:
            self.session.logical += 1
            owner = key not in self.cache
            future = self.cache.setdefault(key, Future())
        if owner:
            try:
                future.set_result(self.session.send(self, slot, role, w))
            except BaseException as e:
                future.set_exception(e)
                raise
        return future.result()

    def request(self, slot, role, w, share=None):
        # Search edits are distinct unless the scheduler explicitly references a shared slot.
        key = digest(w)
        if share:
            who, data = self.slots[share]
            need(who == role and data["wire_hash"] == key, "shared request differs")
            with self.session.lock:
                self.session.logical += 1
        else:
            sid, obj = self.fetch(
                slot, role, w, None if role in ("solve", "gate_solve") else slot
            )
            text, end = verify_reply(obj, w["max_tokens"])
            data = dict(
                source=sid, text=text, finish=end, wire_hash=key, seed=w["seed"]
            )
        need(slot not in self.slots, "duplicate slot")
        self.slots[slot] = (role, data)
        return data

    def skip(self, slot, role, reason, share=None):
        if share:
            need(self.slots[share] == (role, reason), "skipped origin")
        self.slots[slot] = (role, reason)

    def batch(self, jobs):
        def post(x):
            name, t, role, scope, w = x
            return self.fetch(name, role, w, [t, scope])

        need(len({x[2] for x in jobs}) == 1, "mixed roles")
        return self.parallel(
            "edit" if jobs[0][2] in ("edit", "H", "probe") else "solve", post, jobs
        )

    def checkpoint(self, name, value):
        # Public-facing records contain only projections, never samples or replies.
        h = value["h"]
        gate = value["gate"]
        record = dict(
            task=self.task,
            slot=name,
            seed=value["repeat"],
            group=value["group"],
            round=value["round"],
            shared=value["shared"],
            h_status=h["status"] if h else None,
            actor=digest(h["actor"]) if h else None,
            target=digest(h["target"]) if h else None,
            request=h["source"] if h else None,
            active=digest(value["effective_h"]),
            feedback=digest(value["feedback"]),
            feedback_source="F + previous edits" if value["round"] > 1 else "F",
            parent=digest(value["parent_p"]),
            parent_score=value["parent"]["score"]["correct_count"],
            winner=value["winner"],
            kept=digest(value["kept_p"]),
            kept_score=value["kept"]["score"]["correct_count"],
            gate=None
            if not gate
            else dict(
                probes=[
                    (
                        p["version"],
                        p["index"],
                        p["delivered_correct"],
                        p["substitution"],
                    )
                    for p in gate["probes"]
                ],
                **{
                    k: gate[k]
                    for k in ("reason", "accepted", "old_mean", "new_mean", "baseline")
                },
            ),
            candidates=[
                dict(
                    source=c["source"],
                    status=c["status"],
                    decision=c["decision"],
                    policy=digest(c["actor"]),
                    prompt=digest(c["text"]),
                    score=c["validation"]["score"]["correct_count"]
                    if c["validation"]
                    else None,
                )
                for c in value["candidates"]
            ],
        )
        with (self.session.folder / "trace.jsonl").open("a", encoding="utf8") as f:
            f.write(encode(record) + "\n")

    def finish(self, records):
        look = {x["prefix"]: x for x in records}
        links = {}
        for x in records:
            k = x["prefix"]
            n = k.rsplit("/", 1)[0] + "/" + str(x["round"] + 1)
            if n in look:
                y = look[n]
                need(
                    y["parent_p"] == x["kept_p"] and y["parent_h"] == x["effective_h"],
                    "state drift",
                )
                links[k] = dict(
                    next=n,
                    active=digest(x["effective_h"]),
                    self_application=x["group"].startswith("D")
                    and y["h"]["actor"] == y["h"]["target"] == x["effective_h"],
                )
                if x["group"].startswith("D"):
                    need(links[k]["self_application"], "actor drift")
        self.session.put("links.json", links)
        return look

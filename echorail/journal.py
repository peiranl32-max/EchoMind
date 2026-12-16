"""Local checkpoint journal. One OS lock per task, released on process exit."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class TaskBusy(RuntimeError):
    pass


class Journal:
    def __init__(self, path, *, readonly=False):
        self.path = Path(path).resolve()
        self.readonly = readonly
        if readonly:
            return
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS rail_tasks(
                    task TEXT PRIMARY KEY, state TEXT NOT NULL, head TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS rail_events(
                    task TEXT, seq INTEGER, body TEXT NOT NULL, PRIMARY KEY(task,seq));
                CREATE TABLE IF NOT EXISTS rail_results(
                    task TEXT, role TEXT, ref TEXT, payload TEXT NOT NULL,
                    PRIMARY KEY(task,role,ref));
            """)

    def connect(self):
        if self.readonly:
            return closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", timeout=5, uri=True))
        return closing(sqlite3.connect(self.path, timeout=5))

    @contextmanager
    def guard(self, task):
        if not isinstance(task, str) or not task:
            raise ValueError("A nonempty task ID is required")
        directory = self.path.with_name(self.path.name + ".locks")
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / digest(task)).open("a+b") as handle:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise TaskBusy("Task already executing") from exc
            yield

    def load(self, task):
        with self.connect() as db:
            row = db.execute("SELECT state FROM rail_tasks WHERE task=?", (task,)).fetchone()
        if not row:
            raise KeyError(task)
        return json.loads(row[0])

    def result(self, task, role, ref):
        with self.connect() as db:
            return self._read_result(db, task, role, ref)

    @staticmethod
    def _read_result(db, task, role, ref):
        row = db.execute("SELECT payload FROM rail_results WHERE task=? AND role=? AND ref=?",
                         (task, role, ref)).fetchone()
        if not row:
            raise KeyError(ref)
        value = json.loads(row[0])
        if digest(value) != ref:
            raise ValueError("Receipt digest mismatch")
        return value

    def save(self, state, event, detail, result=None):
        task = state["task_id"]
        seq = state["seq"] = state["seq"] + 1
        body = {"event": event, "seq": seq, "time_ns": time.time_ns(), "role": state["role"],
                "status": state["status"], "steps": state["steps"], "tool_calls": state["tool_calls"],
                "estimated_tokens": state["estimated_tokens"], "state_hash": digest(state), **detail}
        with self.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            prev = db.execute("SELECT head FROM rail_tasks WHERE task=?", (task,)).fetchone()
            if (seq == 1) != (prev is None):
                raise ValueError("Task ID already exists or checkpoint missing")
            body["prev"] = prev[0] if prev else None
            body["hash"] = digest([task, body])
            if result is not None:
                db.execute("INSERT OR IGNORE INTO rail_results VALUES(?,?,?,?)",
                           (task, state["role"], body["ref"], encode(result)))
            db.execute("INSERT INTO rail_events VALUES(?,?,?)", (task, seq, encode(body)))
            db.execute("INSERT OR REPLACE INTO rail_tasks VALUES(?,?,?)", (task, encode(state), body["hash"]))

    def trace(self, task):
        """Read a consistent snapshot and check sequence, chain and receipt integrity."""
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT state,head FROM rail_tasks WHERE task=?", (task,)).fetchone()
            if not row:
                raise KeyError(task)
            events = []
            previous = None
            for raw, in db.execute("SELECT body FROM rail_events WHERE task=? ORDER BY seq", (task,)):
                event = json.loads(raw)
                signature = event.pop("hash")
                if (event["prev"] != previous or signature != digest([task, event])
                        or event["seq"] != len(events) + 1):
                    raise ValueError("Event chain mismatch")
                event["hash"] = previous = signature
                if "ref" in event:
                    # A pending writer waits for this snapshot and blocks new readers.
                    # Opening a second connection here would make both wait.
                    event["result"] = self._read_result(db, task, event["role"], event["ref"])
                events.append(event)
            if not events or previous != row[1] or events[-1]["state_hash"] != digest(json.loads(row[0])):
                raise ValueError("Checkpoint mismatch")
            return events

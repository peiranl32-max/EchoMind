"""Real process exit after business commit, before the harness receives its result.

Only one process runs at a time. A local file stands in for a durable Redis
server. This checks restart and dispatch count, not Redis availability,
concurrency control, replica failover, or storage durability on power loss.
"""
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import date
from pathlib import Path

from echorail.applications import hospital, prepare_reschedule
from echorail.runtime import Runtime
from workflows.hospital_booking import HospitalBooking


class _FileStore:
    """The small part of the Redis client interface used by HospitalBooking."""
    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, key):
        return self.data.get(key)

    def pipeline(self):
        return nullcontext(self)

    def watch(self, *keys):
        pass  # Sequential test, no concurrent owner.

    def multi(self):
        pass

    def mget(self, *keys):
        return [self.get(key) for key in keys]

    def mset(self, values):
        self.pending = values

    def execute(self):
        self.data.update(self.pending)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        tmp.replace(self.path)


def _simulator(directory):
    class CountMoves(HospitalBooking):
        def reschedule(self, **args):
            with (directory / "dispatches").open("a", encoding="ascii") as stream:
                stream.write("move\n")
            return super().reschedule(**args)

    return CountMoves(today=date(2026, 12, 11), redis_client=_FileStore(directory / "inventory.json"))


def _child(directory):
    def interrupt(name, result):
        if name == "reschedule_booking" and result["ok"]:
            os._exit(61)

    booking = _simulator(directory)
    facts = prepare_reschedule(booking)
    (directory / "request.json").write_text(json.dumps(facts), encoding="utf-8")
    runtime = Runtime(directory / "harness.sqlite", hospital(booking), after_call=interrupt)
    pending = runtime.start("move", facts)
    assert pending["status"] == "approval"
    runtime.resume("move", approve=True, approval_key=pending["approval"]["key"])
    raise AssertionError("Expected an immediate process exit in after_call")


def test_recover_committed_move_without_a_second_write(tmp_path):
    code = (
        "import runpy, sys; from pathlib import Path; "
        "runpy.run_path('tests/test_echorail_restart.py')['_child'](Path(sys.argv[1]))"
    )
    child = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], timeout=30,
    )
    assert child.returncode == 61
    facts = json.loads((tmp_path / "request.json").read_text(encoding="utf-8"))
    booking = _simulator(tmp_path)
    before_recovery = booking.state(facts["session_id"])["appointment"]
    assert before_recovery["revision"] == 1 and before_recovery["slot"]["id"] == facts["slot_id"]
    assert [entry["action"] for entry in before_recovery["history"]] == ["confirm", "reschedule"]

    recovered = Runtime(tmp_path / "harness.sqlite", hospital(booking)).resume("move")
    assert recovered["status"] == "completed"
    assert recovered["answer"] == {"ok": True, "slot_id": facts["slot_id"], "revision": 1}
    assert booking.state(facts["session_id"])["appointment"] == before_recovery
    assert (tmp_path / "dispatches").read_text(encoding="ascii").splitlines() == ["move"]

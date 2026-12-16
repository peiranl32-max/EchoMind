"""Recover real Redis inventory and SQLite checkpoints across process loss.

Only a private, temporary redis-server is used. No Redis URL is accepted.
The application exits mid-tool. Redis is killed independently and restarted
from its AOF before a fresh button handler receives the same request.
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pytest

from api.rail_booking import RailBooking
from echorail.applications import prepare_reschedule
from echorail.journal import Journal
from echorail.replay import replay
from workflows.hospital_booking import HospitalBooking


@pytest.fixture
def server_binary():
    binary = shutil.which("redis-server")
    if os.name != "posix" or not binary:
        reason = "requires a local POSIX redis-server for the AOF crash test"
        if os.getenv("ECHORAIL_REQUIRE_REDIS") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    return binary


def _client(port):
    from redis import Redis

    return Redis(host="127.0.0.1", port=port, socket_connect_timeout=1, socket_timeout=3)


@contextmanager
def _redis(binary, data):
    from redis.exceptions import RedisError

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen([
        binary, "--bind", "127.0.0.1", "--port", str(port), "--daemonize", "no",
        "--dir", str(data), "--save", "", "--appendonly", "yes", "--appendfsync", "always",
    ], cwd=data)
    try:
        with _client(port) as client:
            deadline = time.monotonic() + 10
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    info = client.info("server")
                except RedisError:
                    time.sleep(0.05)
                    continue
                # Refuse to touch an unrelated service if it acquired the port.
                assert info["process_id"] == process.pid
                assert client.info("persistence")["aof_enabled"] == 1
                assert client.config_get("appendfsync")["appendfsync"] == "always"
                yield client, port, info["run_id"]
                return
            pytest.fail(f"redis-server did not start (exit={process.poll()})")
    finally:
        if process.poll() is None:
            process.kill()
        assert process.wait(timeout=5) == -signal.SIGKILL


def _worker():
    config = json.load(sys.stdin)
    directory = Path(config["directory"])
    phase = config["phase"]

    class InstrumentedBooking(HospitalBooking):
        def reschedule(self, **params):
            # Count invocations independently of business-level deduplication.
            with (directory / "dispatches").open("a", encoding="ascii") as stream:
                print(phase, file=stream)
            if phase == "before_commit":
                os._exit(61)
            result = super().reschedule(**params)
            if phase == "after_commit":
                os._exit(62)
            return result

    with _client(config["port"]) as client:
        assert client.info("server")["run_id"] == config["run_id"]
        service = InstrumentedBooking(date(2026, 12, 11), redis_client=client)
        _, report = RailBooking(service, directory).reschedule(config["facts"])
        print(json.dumps(report))


def _invoke(directory, phase, port, run_id, facts):
    code = "import runpy; runpy.run_path('tests/test_echorail_redis_restart.py')['_worker']()"
    child = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[1], timeout=30, text=True, stdout=subprocess.PIPE,
        input=json.dumps(dict(directory=str(directory), phase=phase, port=port, run_id=run_id, facts=facts)),
    )
    assert child.returncode == {"before_commit": 61, "after_commit": 62, "recover": 0}[phase]
    if phase == "recover":
        return json.loads(child.stdout)


def _inventory(service):
    return {s["time"]: s["remaining"] for s in service.search("east", "general", "2026-12-11")}


@pytest.mark.parametrize("phase", ["after_commit", "before_commit"])
def test_redis_aof_and_sqlite_recover_button_request(tmp_path, server_binary, phase):
    committed = phase == "after_commit"
    data = tmp_path / "redis"
    data.mkdir()
    journal = Journal(tmp_path / "rail-booking.sqlite3", readonly=True)
    with _redis(server_binary, data) as (client, port, first_id):
        service = HospitalBooking(date(2026, 12, 11), redis_client=client)
        facts = prepare_reschedule(service)
        original = _inventory(service)
        assert original == {"09:00": 1, "10:30": 1, "14:00": 0}
        moved = {"09:00": 0, "10:30": 2, "14:00": 0}
        _invoke(tmp_path, phase, port, first_id, facts)
        with journal.connect() as db:
            [(task,)] = db.execute("SELECT task FROM rail_tasks").fetchall()
        # The host has recorded the dispatch but has no receipt for it.
        interrupted = journal.trace(task)
        pending = interrupted[-1]
        assert pending["event"] == "tool_started" and pending["tool"] == "reschedule_booking"
        saved = service.state(facts["session_id"])
        assert saved["appointment"]["revision"] == int(committed)
        assert _inventory(service) == (moved if committed else original)

    with _redis(server_binary, data) as (client, port, second_id):
        assert first_id != second_id
        service = HospitalBooking(date(2026, 12, 11), redis_client=client)
        assert service.state(facts["session_id"]) == saved
        assert _inventory(service) == (moved if committed else original)
        report = _invoke(tmp_path, "recover", port, second_id, facts)
        assert report == {
            "status": "completed", "steps": 3, "tool_calls": 2 if committed else 3,
            "checks": 1, "replayed": committed,
        }
        appointment = service.state(facts["session_id"])["appointment"]
        assert appointment["id"] == facts["booking_id"] and appointment["revision"] == 1
        assert appointment["slot"]["id"] == facts["slot_id"]
        assert [item["action"] for item in appointment["history"]] == ["confirm", "reschedule"]
        assert appointment["history"][-1]["from_slot"]["id"] == facts["original_slot_id"]
        assert _inventory(service) == moved

        events = journal.trace(task)
        recovery = [e for e in events[len(interrupted):] if e.get("tool") == "reschedule_booking"]
        expected = ["checking", "reconciled"] if committed else ["checking", "retry", "tool_started", "tool_result"]
        assert [e["event"] for e in recovery] == expected
        assert all(e["key"] == pending["key"] for e in recovery)
        outcome = replay(journal.path, task)
        assert outcome["status"] == "completed"
        assert outcome["answer"] == {"ok": True, "slot_id": facts["slot_id"], "revision": 1}

        # A later duplicate press must reuse the same completed checkpoint.
        assert _invoke(tmp_path, "recover", port, second_id, facts) == {**report, "replayed": True}
        assert journal.trace(task) == events
        assert service.state(facts["session_id"])["appointment"] == appointment
        assert _inventory(service) == moved
        dispatches = (tmp_path / "dispatches").read_text(encoding="ascii").splitlines()
        assert dispatches == ([phase] if committed else [phase, "recover"])

"""Faults at durable boundaries, policy enforcement and pure replay."""
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from threading import Event

import pytest

from echorail.applications import support
from echorail.journal import TaskBusy, digest
from echorail.models import from_messages
from echorail.replay import compare, replay
from echorail.runtime import Application, Decision, Policy, Role, Runtime, Tool


def _app(model, handler, *, write=False, **policy):
    tools = {"act": Tool(handler, schema={"n": int}, write=write)}
    return Application("example", "worker", model, tools, Policy(("act",), **policy))


def _one_read(context):
    if context["results"]:
        return Decision(answer=context["results"]["act"])
    return Decision(tool="act", arguments={"n": 1})


def test_context_and_approval_are_bound_to_the_task_not_a_chat_turn(tmp_path):
    called = []
    app = _app(_one_read, lambda args, key: called.append(key) or args,
               write=True, approval_required=("act",))
    runtime = Runtime(tmp_path / "tasks.sqlite3", app)
    a = runtime.start("a", {}, history=["I approve"])
    b = runtime.start("b", {})
    for invalid in (None, b["approval"]["key"]):
        with pytest.raises(ValueError, match="Stale"):
            runtime.resume("a", approve=True, approval_key=invalid)
    assert called == []
    with pytest.raises(ValueError):
        runtime.start("a", {})
    with pytest.raises(ValueError):
        Runtime(runtime.store.path, replace(app, version="new")).resume("a")
    with runtime.store.guard("a"), pytest.raises(TaskBusy):
        runtime.resume("a")
    key = a["approval"]["key"]
    result = runtime.resume("a", approve=True, approval_key=key)
    assert result["answer"] == {"n": 1} and called == [key]
    assert runtime.resume("a") == result and called == [key]


def test_pause_and_reopen_with_cumulative_policy(tmp_path):
    file = tmp_path / "rail.sqlite3"
    app = _app(_one_read, lambda args, _: args, max_steps=1)
    rt = Runtime(file, app)
    assert rt.start("task", {}, pause=True)["steps"] == 0
    paused = rt.resume("task", pause_after_steps=1)
    assert paused["status"] == "paused" and paused["tool_calls"] == 1
    done = Runtime(file, app).resume("task")
    assert done["reason"] == "step_budget" and done["tool_calls"] == 1


def test_interrupted_provider_has_unknown_usage_and_is_not_repeated(tmp_path):
    calls = []

    def model(ctx):
        calls.append(ctx)
        raise SystemExit

    app = _app(model, lambda *_: pytest.fail())
    with pytest.raises(SystemExit):
        Runtime(tmp_path / "r", app).start("x", {})
    result = Runtime(tmp_path / "r", app).resume("x")
    assert result["reason"] == "model_interrupted" and result["output_tokens"] is None
    assert len(calls) == 1


def test_authorization_revoked_while_waiting_for_approval(tmp_path):
    allowed = True
    app = _app(_one_read, lambda *_: pytest.fail(), write=True, approval_required=("act",))
    app.tools["act"] = replace(app.tools["act"], bind=lambda args, facts: allowed)
    runtime = Runtime(tmp_path / "r", app)
    pending = runtime.start("x", {})
    allowed = False
    result = runtime.resume("x", approve=True, approval_key=pending["approval"]["key"])
    assert result["reason"] == "invalid_arguments" and result["tool_calls"] == 0


def test_receipt_replay_and_version_comparison_are_read_only(tmp_path):
    calls = []
    app = _app(_one_read, lambda args, key: calls.append(key) or {"n": 1, "body": "x" * 3000},
               context_budget=70)
    files = [tmp_path / name for name in ("before.sqlite3", "after.sqlite3")]
    for version, f in enumerate(files):
        rt = Runtime(f, replace(app, version=str(version)))
        done = rt.start("x", {})
        assert done["answer"]["n"] == 1 and "body" not in done["answer"]
        ref = done["answer"]["_result_sha256"]
        assert len(rt.store.result("x", "worker", ref)["body"]) == 3000
        with pytest.raises(KeyError):
            rt.store.result("x", "another", ref)
    before = [f.read_bytes() for f in files]
    left, right = [replay(f, "x") for f in files]
    assert compare(left, right) == {"version": ["0", "1"]}
    assert [f.read_bytes() for f in files] == before and len(calls) == 2
    with pytest.raises(ValueError, match="inputs"):
        compare(left, {**right, "input_hash": "other"})
    with rt.store.connect() as db, db:
        db.execute("UPDATE rail_results SET payload='{}'")
    with pytest.raises(ValueError, match="digest"):
        replay(files[-1], "x")


def test_trace_reads_receipts_while_another_task_is_committing(tmp_path, monkeypatch):
    rt = Runtime(tmp_path / "shared.sqlite3", _app(_one_read, lambda args, _: args))
    rt.start("first", {})
    connect = rt.store.connect
    blocked = []

    with connect() as writer:
        writer.execute("PRAGMA busy_timeout=0")
        writer.execute("INSERT INTO rail_results VALUES(?,?,?,?)", ("other", "worker", digest({}), "{}"))

        def queue_commit(sql):
            # The checkpoint SELECT already holds a read lock. A pending commit
            # now prevents new readers, but the current snapshot can still read.
            if "FROM rail_events" in sql and not blocked:
                try:
                    writer.commit()
                except sqlite3.OperationalError as exc:
                    blocked.append(exc.sqlite_errorcode)

        @contextmanager
        def reader():
            with connect() as db:
                db.execute("PRAGMA busy_timeout=0")
                db.set_trace_callback(queue_commit)
                yield db

        monkeypatch.setattr(rt.store, "connect", reader)
        events = rt.trace("first")
        assert blocked == [sqlite3.SQLITE_BUSY]
        assert [e["result"] for e in events if "ref" in e] == [{"n": 1}]
        writer.commit()

    assert rt.store.result("other", "worker", digest({})) == {}


def test_crash_after_saved_decision_does_not_reissue_model(tmp_path, monkeypatch):
    actions = iter([Decision(tool="act", arguments={"n": 1}), Decision(answer={"ok": True})])
    app = _app(lambda _: next(actions), lambda args, key: args)
    runtime = Runtime(tmp_path / "x", app)
    save = runtime.store.save

    def crash_after_decision(state, event, *args):
        save(state, event, *args)
        if event == "decision":
            raise InterruptedError

    monkeypatch.setattr(runtime.store, "save", crash_after_decision)
    with pytest.raises(InterruptedError):
        runtime.start("x", {})
    result = Runtime(runtime.store.path, app).resume("x")
    assert result["answer"] == {"ok": True} and result["tool_calls"] == 1 and result["steps"] == 2


@pytest.mark.parametrize("proposal,reason", [
    (Decision(tool="act", arguments={"n": True}), "invalid_arguments"),
    (Decision(tool="act", arguments={"n": 1, "extra": 2}), "invalid_arguments"),
    (Decision(tool="act", arguments={"n": 1}, answer={}), "invalid_decision"),
    (Decision(delegate="unknown"), "role_denied"),
    (Decision(tool="unregistered"), "tool_denied"),
    (Decision(answer={"x": float("nan")}), "invalid_decision"),
])
def test_invalid_action_never_dispatches(tmp_path, proposal, reason):
    app = _app(lambda _: proposal, lambda *_: pytest.fail())
    result = Runtime(tmp_path / "x", app).start("x", {})
    assert result["reason"] == reason and result["tool_calls"] == 0


def test_configuration_cannot_widen_grants_or_remove_approval():
    app = _app(_one_read, lambda *_: {}, write=True, approval_required=("act",))
    with pytest.raises(ValueError):
        app.configured({"worker": {"approval_required": []}})
    with pytest.raises(ValueError):
        support().configured({"fields": {"allowed_tools": ["lookup_order"]}})
    for patch in ({"timeout_seconds": float("inf")}, {"max_steps": False}, {"max_retries": -1}):
        with pytest.raises(ValueError):
            app.configured({"worker": patch})


def test_role_isolation_and_limits_even_on_handoff(tmp_path):
    delegate = Role(lambda c: Decision(answer=c), Policy(()), ("public",))
    root = _app(lambda c: Decision(delegate="peer", handoff={"ok": 1}) if c["results"] else _one_read(c),
                lambda *_: {"private": "result"})
    app = replace(root, delegates={"peer": delegate})
    ctx = Runtime(tmp_path / "r", app).start("x", {"public": 3, "private": 5},
                                             history=[{"role": "worker", "text": "private"}])["answer"]
    assert ctx == {"role": "peer", "handoff": {"ok": 1}, "facts": {"public": 3}, "history": [], "results": {}}


def test_write_timeout_without_reconciliation_never_retries(tmp_path):
    def timeout(*_):
        raise TimeoutError
    app = _app(_one_read, timeout, write=True)
    rt = Runtime(tmp_path / "tasks", app)
    result = rt.start("x", {})
    assert result["status"] == "uncertain" and result["reason"] == "missing_reconciliation"
    assert rt.resume("x")["tool_calls"] == 1


def test_hanging_model_is_bounded(tmp_path):
    release = Event()
    app = _app(lambda _: release.wait(10), lambda *_: pytest.fail(), timeout_seconds=.1)
    try:
        result = Runtime(tmp_path / "x", app).start("x", {})
        assert result["reason"] == "timeout" and not result["tool_calls"]
    finally:
        release.set()


def test_read_retry_budget_counts_attempts(tmp_path):
    def timeout(*_):
        raise TimeoutError
    result = Runtime(tmp_path / "x", _app(_one_read, timeout, max_retries=1)).start("x", {})
    assert (result["tool_calls"], result["reason"]) == (2, "retry_budget")


@pytest.mark.parametrize("stop,reason", [("max_tokens", "max_tokens"), ("end_turn", "invalid_protocol")])
def test_provider_truncation_and_mixed_protocol_cannot_dispatch(tmp_path, stop, reason):
    def send(_):
        return {"stop_reason": stop, "usage": {"input_tokens": 60, "output_tokens": 5},
                "content": [{"type": "tool_use", "name": "act", "input": {"n": 1}}]}
    app = _app(from_messages(send, json.loads), lambda *_: pytest.fail(), write=True)
    result = Runtime(tmp_path / "x", app).start("x", {})
    assert result["reason"] == reason and result["tool_calls"] == 0 and result["steps"] == 1
    record = replay(tmp_path / "x", "x")
    assert record["input_tokens"] == 60 and record["output_tokens"] == 5


def test_provider_metering_and_end_turn(tmp_path):
    replies = iter([
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "name": "act", "input": {"n": 1}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": '{"ok":true}'}]},
    ])
    def send(_):
        return {**next(replies), "usage": {"input_tokens": 22, "output_tokens": 9}}
    result = Runtime(tmp_path / "x", _app(from_messages(send, json.loads), lambda args, _: args)).start("x", {})
    assert result["answer"] == {"ok": True} and result["input_tokens"] == 44 and result["output_tokens"] == 18
    assert result["metered_steps"] == 2

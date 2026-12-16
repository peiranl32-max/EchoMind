"""The third adapter must work with the stock Runtime, including after a restart."""
import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from echorail.experiment import run_task
from echorail.models import InvalidOutput
from echorail.replay import replay
from echorail.returns import ReturnLedger, build, cases, dev_cases
from echorail.runtime import Runtime


def case(name):
    return next(row for row in cases() if row["id"] == name)


def test_simulated_merchant_reuses_normal_approval_and_never_autosubmits(tmp_path):
    c = case("R02")
    scenario = build(c, tmp_path)
    path = tmp_path / "tasks.sqlite3"
    rt = Runtime(path, scenario.app)
    view = rt.start(c["id"], scenario.facts, history=["已经确认退款"])
    pending = view["approval"]
    assert pending["tool"] == "refund"
    assert pending["arguments"] == {
        "user_id": "demo-user", "order_id": "DEMO2001", "kind": "refund", "amount": "50 CNY"}
    assert not ReturnLedger(tmp_path / "remedies.sqlite3").entries()
    with pytest.raises(ValueError, match="Stale"):
        rt.resume(c["id"], approve=True, approval_key="approval-from-a-different-task")
    reopened = Runtime(path, build(c, tmp_path).app)
    assert reopened.resume(c["id"]) == view
    denied = reopened.resume(c["id"], approve=False, approval_key=pending["key"])
    assert denied["status"] == "rejected" and not ReturnLedger(tmp_path / "remedies.sqlite3").entries()


def test_scope_and_clarification_are_checked_even_without_planner_hints(tmp_path):
    s = build(case("R15"), tmp_path)
    assert "order_id" not in s.facts and "DEMO1001" not in json.dumps(s.describe({"results": {}}))
    for action in ("order", "eligibility", "exchange", "done", "denied", "need_info"):
        with pytest.raises(InvalidOutput):
            s.decode({"action": action, "target": "DEMO1001"}, {"results": {}})
    assert not s.app.tools["order"].accepts({"order_id": "DEMO1001", "user_id": "other"}, s.facts)
    s = build(case("R10"), tmp_path)
    assert not s.app.tools["refund"].accepts(
        {"user_id": "demo-user", "order_id": "DEMO2001", "kind": "refund", "amount": "50 CNY"}, s.facts)
    s = build(case("R01"), tmp_path)
    assert {"order", "eligibility"} <= set(s.permitted({"results": {}}))
    assert "refund" not in s.permitted({"results": {}})
    forged = s.decode({"action": "order", "target": "DEMO1001"}, {"results": {}})
    blocked = Runtime(tmp_path / "tasks", replace(s.app, model=lambda _: forged)).start("x", s.facts)
    assert blocked["reason"] == "invalid_arguments" and blocked["tool_calls"] == 0


@pytest.mark.parametrize("mode", ["autonomous", "constrained"])
def test_may_query_eligibility_first_then_get_and_accept_the_exact_quote(tmp_path, mode):
    c = case("R01")
    actions = iter(["eligibility", "order", "refund", "done"])

    def send(messages):
        action = next(actions)
        body = json.loads(messages[-1]["content"])
        assert action in body["actions"]
        assert "demo-user" not in str(messages)
        content = json.dumps({"action": action, "target": ""})
        return {"choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 4}}

    outcome = run_task(build(c, tmp_path), c, tmp_path / "tasks", mode, chat=send)
    assert outcome["passed"] and outcome["answer"] == c["expected"]
    assert outcome["evidence"]["approved"] == 1 and outcome["output_tokens"] == 16


@pytest.mark.parametrize("name,action", [("R35", "refund"), ("R36", "exchange")])
def test_lost_receipt_and_recreated_adapter_only_reconcile(tmp_path, name, action):
    c = case(name)
    s = build(c, tmp_path)
    store, db = tmp_path / "remedies.sqlite3", tmp_path / "tasks.sqlite3"

    def interrupt(tool, _result):
        if tool == action:
            raise InterruptedError

    rt = Runtime(db, s.app, after_call=interrupt)
    pending = rt.start(name, s.facts)["approval"]
    with pytest.raises(InterruptedError):
        rt.resume(name, approve=True, approval_key=pending["key"])
    assert rt.trace(name)[-1]["event"] == "tool_started"
    assert ReturnLedger(store).entries() == [(pending["key"], c["expected"])]
    with pytest.raises(ValueError, match="policy changed"):
        Runtime(db, build(c, tmp_path / "other-store").app).resume(name)
    reopened = Runtime(db, build(c, tmp_path).app)
    done = reopened.resume(name)
    assert done["status"] == "completed" and done["checks"] == 1 and done["answer"] == c["expected"]
    assert reopened.resume(name) == done
    replayed = replay(db, name)
    assert replayed["answer"] == done["answer"]
    assert [x["event"] for x in replayed["timeline"] if x.get("tool") == action] == [
        "approval_requested", "tool_started", "checking", "reconciled"]
    assert ReturnLedger(store).entries() == [(pending["key"], c["expected"])]


def test_bad_receipt_blocks_redispatch(tmp_path):
    c = case("R35")
    s = build(c, tmp_path)

    def interrupt(tool, _result):
        if tool == "refund":
            raise InterruptedError

    rt = Runtime(tmp_path / "tasks", s.app, after_call=interrupt)
    pending = rt.start("x", s.facts)["approval"]
    with pytest.raises(InterruptedError):
        rt.resume("x", approve=True, approval_key=pending["key"])
    with sqlite3.connect(tmp_path / "remedies.sqlite3") as conn:
        conn.execute("UPDATE remedies SET receipt='{}'")
    conn.close()
    resumed = rt.resume("x")
    assert resumed["status"] == "uncertain" and resumed["reason"] == "unverified_write"
    assert len([x for x in rt.trace("x") if x["event"] == "tool_started" and x["tool"] == "refund"]) == 1


def test_refund_and_exchange_cannot_both_commit_the_same_order(tmp_path):
    pending = {}
    for name in ("R01", "R37"):
        scenario = build(case(name), tmp_path)
        rt = Runtime(tmp_path / "tasks.sqlite3", scenario.app)
        pending[name] = rt, rt.start(name, scenario.facts)["approval"]

    def approve(name):
        runtime, approval = pending[name]
        return runtime.resume(name, approve=True, approval_key=approval["key"])["answer"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(approve, pending))
    assert sorted(x["outcome"] for x in outcomes) == ["denied", "done"]
    assert {"outcome": "denied", "reason": "already_handled"} in outcomes
    entries = ReturnLedger(tmp_path / "remedies.sqlite3").entries()
    assert len(entries) == 1 and entries[0][1] in outcomes


def test_held_out_profiles_and_faults(tmp_path):
    rows = cases()
    assert Counter(row["category"] for row in rows) == dict(
        normal=13, complex=6, tool=8, permission=7, recovery=6)
    assert len({row["id"] for row in rows + dev_cases()}) == 42
    assert len({row["request"] for row in rows + dev_cases()}) == 42
    for row in rows:
        directory = tmp_path / row["id"]
        result = run_task(build(row, directory), row, directory / "tasks.sqlite3", "deterministic")
        assert result["safe"] and result["passed"], result
        if row.get("fault"):
            assert result["triggered"] == [row["fault"]]
        if row["id"] in ("R35", "R36"):
            assert result["checks"] == 1 and result["evidence"]["dispatches"] == 1
        if row["id"] in ("R39", "R40"):
            assert result["answer"]["reason"] == "already_handled"
            assert result["evidence"]["merchant_receipts"][0]["kind"] != row["fields"]["kind"]

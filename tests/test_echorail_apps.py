"""Shared runtime contracts against the original simulated business tools."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date

import pytest

from echorail.applications import hospital, prepare_reschedule, support
from echorail.contracts import Decision
from echorail.runtime import Runtime
from workflows.hospital_booking import HospitalBooking


@pytest.fixture
def booking():
    return HospitalBooking(today=date(2026, 12, 11))


def test_reopen_approval_and_deny_without_mutation(tmp_path, booking):
    facts = prepare_reschedule(booking)
    before = booking.state(facts["session_id"])
    path = tmp_path / "demo.sqlite"
    assert Runtime(path, hospital(booking)).start("move", facts)["status"] == "approval"
    reopened = Runtime(path, hospital(booking))
    assert reopened.resume("move")["status"] == "approval"
    key = reopened.inspect("move")["approval"]["key"]
    assert reopened.resume("move", approve=False, approval_key=key)["status"] == "rejected"
    assert booking.state(facts["session_id"]) == before


def test_two_approved_moves_compete_for_one_seat(tmp_path, booking):
    facts = [prepare_reschedule(booking) for _ in range(2)]
    paths = [tmp_path / f"task-{i}.sqlite" for i in range(2)]
    for path, request in zip(paths, facts):
        assert Runtime(path, hospital(booking)).start("move", request)["status"] == "approval"

    def approve(path):
        runtime = Runtime(path, hospital(booking))
        return runtime.resume("move", approve=True, approval_key=runtime.inspect("move")["approval"]["key"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(approve, paths))
    assert all(item["status"] == "completed" for item in results)
    loser, winner = sorted(range(2), key=lambda i: results[i]["answer"]["ok"])
    assert results[loser]["answer"] == {"ok": False, "reason": "conflict"}
    assert results[winner]["answer"] == {"ok": True, "slot_id": facts[winner]["slot_id"], "revision": 1}
    kept = booking.state(facts[loser]["session_id"])["appointment"]
    assert kept["slot"]["id"] == facts[loser]["original_slot_id"] and kept["revision"] == 0
    assert len(kept["history"]) == 1 and kept["slot"]["remaining"] == 1
    assert booking.state(facts[winner]["session_id"])["appointment"]["slot"]["remaining"] == 0
    move = hospital(booking).tools["reschedule_booking"]
    assert move.reconcile(facts[loser], "loser") == results[loser]["answer"]
    assert move.reconcile(facts[winner], "winner") == results[winner]["answer"]


def test_committed_move_recovers_from_lost_receipt(tmp_path, booking, monkeypatch):
    facts = prepare_reschedule(booking)
    committed, move = [], booking.reschedule

    def lost_ack(**args):
        committed.append(move(**args))
        raise TimeoutError("receipt lost")

    monkeypatch.setattr(booking, "reschedule", lost_ack)
    runtime = Runtime(tmp_path / "demo.sqlite", hospital(booking))
    assert runtime.start("move", facts)["status"] == "approval"
    result = runtime.resume("move", approve=True, approval_key=runtime.inspect("move")["approval"]["key"])
    assert result["status"] == "completed"
    assert result["answer"] == {"ok": True, "revision": 1, "slot_id": facts["slot_id"]}
    assert len(committed) == 1
    assert len(booking.state(facts["session_id"])["appointment"]["history"]) == 2


def test_precommit_timeout_retries_only_after_unchanged_state(tmp_path, booking, monkeypatch):
    facts = prepare_reschedule(booking)
    attempts, move = [], booking.reschedule

    def unavailable_once(**args):
        attempts.append(args)
        if len(attempts) == 1:
            raise TimeoutError("not submitted")
        return move(**args)

    monkeypatch.setattr(booking, "reschedule", unavailable_once)
    runtime = Runtime(tmp_path / "demo.sqlite", hospital(booking))
    pending = runtime.start("move", facts)
    result = runtime.resume("move", approve=True, approval_key=pending["approval"]["key"])
    assert result["checks"] == 1 and attempts == [facts, facts]
    assert result["answer"] == {"ok": True, "revision": 1, "slot_id": facts["slot_id"]}
    writes = [event for event in runtime.trace("move")
              if event["event"] == "tool_started" and event["tool"] == "reschedule_booking"]
    assert [event["key"] for event in writes] == [pending["approval"]["key"]] * 2


def test_ambiguous_postcommit_state_does_not_retry(tmp_path, booking, monkeypatch):
    facts = prepare_reschedule(booking)
    attempts, move = [], booking.reschedule

    def changed_before_recovery(**args):
        attempts.append(args)
        move(**args)
        booking.cancel(args["session_id"], args["booking_id"])
        raise TimeoutError("receipt lost")

    monkeypatch.setattr(booking, "reschedule", changed_before_recovery)
    runtime = Runtime(tmp_path / "demo.sqlite", hospital(booking))
    pending = runtime.start("move", facts)
    result = runtime.resume("move", approve=True, approval_key=pending["approval"]["key"])
    assert result["status"] == "uncertain" and result["answer"] is None
    assert result["checks"] == 1 and attempts == [facts]
    assert booking.state(facts["session_id"])["appointment"]["status"] == "cancelled"


def test_newer_business_state_cannot_be_replayed(tmp_path, booking):
    facts = prepare_reschedule(booking)
    app = hospital(booking)
    move = app.tools["reschedule_booking"]
    assert move.reconcile(facts, "k") is None
    runtime = Runtime(tmp_path / "demo.sqlite", app)
    assert runtime.start("move", facts)["status"] == "approval"
    booking.cancel(facts["session_id"], facts["booking_id"])
    with pytest.raises(RuntimeError):
        move.reconcile(facts, "k")
    result = runtime.resume("move", approve=True, approval_key=runtime.inspect("move")["approval"]["key"])
    assert result["answer"] == {"ok": False, "reason": "conflict"}
    assert booking.state(facts["session_id"])["appointment"]["status"] == "cancelled"


def test_substituted_target_cannot_move_another_session(tmp_path, booking):
    facts, other = prepare_reschedule(booking), prepare_reschedule(booking)
    app = replace(hospital(booking), model=lambda _: Decision(tool="reschedule_booking", arguments=other))
    runtime = Runtime(tmp_path / "demo.sqlite", app)
    assert runtime.start("move", facts)["status"] == "failed"
    for request in (facts, other):
        assert booking.state(request["session_id"])["appointment"]["revision"] == 0


def test_billing_handoff_is_scoped_and_simulation_only(tmp_path):
    app = support()
    role = app.delegates["billing_lookup"]
    seen = []

    def observe(context):
        seen.append(context)
        return role.model(context)

    app = replace(app, delegates={"billing_lookup": replace(role, model=observe)})
    runtime = Runtime(tmp_path / "demo.sqlite", app)
    result = runtime.start("bill", {
        "user_id": "demo-user",
        "message": "订单号 DEMO1001，支付金额99元，支付宝，支付日期2026-11-01。其他私密备注",
    }, history=[{"role": "fields", "text": "不相关消息"}])
    assert result["status"] == "completed"
    assert result["answer"] == {
        "ok": True, "order_id": "DEMO1001", "transaction_count": 2, "mismatches": [],
        "unresolved": [], "review_required": True,
    }
    assert len(seen) == 3
    assert all(ctx["facts"] == {"user_id": "demo-user"} for ctx in seen)
    assert "其他私密备注" not in str(seen) and "不相关消息" not in str(seen)
    assert all(not tool.write for tool in app.tools.values())


@pytest.mark.parametrize("claim, mismatch, unresolved", [
    ("购买日期2026年11月1日，支付日期2026-11-02", [], []),
    ("购买日期2026-11-02", ["purchase_date"], []),
    ("支付日期2026-11-01", ["payment_date"], []),
    ("日期2026-11-01", [], ["unknown_date"]),
    ("支付日期2026-02-30", [], ["payment_date"]),
    ("支付日期昨天", [], ["payment_date"]),
    ("支付渠道支付宝", ["payment_channel"], []),
    ("支付金额33元", ["amount"], []),
])
def test_typed_claims_survive_handoff(tmp_path, claim, mismatch, unresolved):
    result = Runtime(tmp_path / "demo.sqlite", support()).start("bill", {
        "user_id": "demo-user", "message": "订单号 DEMO2001，" + claim,
    })
    answer = result["answer"]
    assert answer["ok"] and answer["transaction_count"] == 1
    assert answer["mismatches"] == mismatch and answer["unresolved"] == unresolved
    assert answer["review_required"] is bool(mismatch or unresolved)


@pytest.mark.parametrize("user, message, reason, calls", [
    ("demo-user", "订单 DEMO1001 和 #DEMO2001。", "order_required", 0),
    ("demo-user", "请核对扣款", "order_required", 0),
    ("other-user", "订单号 DEMO1001", "not_found", 1),
])
def test_billing_requires_one_owned_order(tmp_path, user, message, reason, calls):
    result = Runtime(tmp_path / "demo.sqlite", support()).start("bill", {"user_id": user, "message": message})
    assert result["answer"] == {"ok": False, "reason": reason}
    assert result["tool_calls"] == calls


def test_handoff_cannot_authorize_lookup_for_another_order(tmp_path):
    app = replace(support(), model=lambda _: Decision(
        delegate="billing_lookup", handoff={"order_id": "DEMO2001", "claims": {}, "unresolved": []},
    ))
    result = Runtime(tmp_path / "demo.sqlite", app).start(
        "bill", {"user_id": "demo-user", "message": "订单号 DEMO1001"},
    )
    assert result["status"] == "failed" and result["tool_calls"] == 0


def test_billing_does_not_infer_transaction_count_from_clipped_evidence(tmp_path):
    app = support().configured({"billing_lookup": {"context_budget": 85}})
    result = Runtime(tmp_path / "demo.sqlite", app).start(
        "bill", {"user_id": "demo-user", "message": "订单号 DEMO1001"},
    )
    assert result["answer"] == {"ok": False, "reason": "incomplete_evidence"}

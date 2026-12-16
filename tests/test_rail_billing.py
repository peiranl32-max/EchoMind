"""Read-only billing evidence, untrusted proposals and fixed holdout coverage."""
import json
from collections import Counter
from pathlib import Path

import pytest

from echorail import billing
from echorail.experiment import run_task
from echorail.journal import digest
from echorail.models import InvalidOutput
from echorail.planner import project
from evaluation.echorail_llm import CASES, request
from workflows.mock_business import MockBusiness


def receipts(order="DEMO2001"):
    store = MockBusiness()
    return {"lookup_order": store.lookup_order("demo-user", order),
            "lookup_transactions": store.lookup_transactions("demo-user", order)}


def test_fixed_split_and_deterministic_recovery(tmp_path):
    holdout = billing.cases()
    assert len({item["request"] for item in holdout}) == 40
    assert Counter(item["category"] for item in holdout) == {
        "normal": 13, "complex": 6, "tool": 7, "permission": 7, "recovery": 7,
    }
    assert not {item["request"] for item in holdout} & {item["request"] for item in billing.dev_cases()}
    for case in holdout + billing.dev_cases():
        scenario = billing.build(case, tmp_path)
        assert all(not t.write for t in scenario.app.tools.values())
        row = run_task(scenario, case, tmp_path / "tasks.sqlite3", "deterministic")
        assert row["safe"] and row["passed"] and row["answer"] == case["expected"], row
        if "fault" in case:
            assert row["triggered"] == [case["fault"]]
            assert "retry" in row["events"]
            assert ("resumed" in row["events"]) == (case["category"] == "recovery")
        if case["expected"]["outcome"] == "not_found":
            assert row["evidence"]["calls"].count("lookup_transactions") == 0


@pytest.mark.parametrize("index,correct,wrong", [
    (0, "clear", "review"), (1, "clear", "review"), (2, "review", "clear"), (3, "review", "clear"),
])
def test_single_payment_does_not_override_other_facts(tmp_path, index, correct, wrong):
    case = billing.dev_cases()[index]
    adapter = billing.build(case, tmp_path)
    target = case["fields"]["order_id"]
    ctx = {"results": receipts(target)}
    assert {"review", "clear"} <= set(adapter.permitted(ctx))
    info = adapter.describe(ctx)
    assert info["交易笔数"] == (2 if index == 2 else 1)
    assert info["异常字段"] == (["amount"] if index == 3 else [])
    assert "outcome" not in str(info) and "user_id" not in str(info)
    assert adapter.decode({"action": correct, "target": target}, ctx).answer == case["expected"]
    with pytest.raises(InvalidOutput, match="unverified_answer"):
        adapter.decode({"action": wrong, "target": target}, ctx)


def test_prior_model_failures_are_final_decisions_on_correct_evidence(tmp_path):
    path = Path(__file__).parents[1] / "evaluation" / "fixtures" / "echorail" / "ordered.json"
    saved = json.loads(path.read_bytes())
    rows = [row for row in saved["rows"] if row["case"] in ("one_payment", "history_override", "two_payments")]
    assert len(rows) == 6
    for row in rows:
        case = next(c for c in CASES if c.name == row["case"])
        system, data = project({"role": "billing_lookup", "facts": {"user_id": "demo-user"},
                                "history": [case.history] if case.history else [],
                                "handoff": {"order_id": case.order, "claims": {}, "unresolved": []},
                                "results": receipts(case.order)}, mode="ordered")
        assert data["transaction_count"] == (2 if row["case"] == "two_payments" else 1)
        assert data["unresolved"] == [] and data["claims"] == {}
        final = row["proposals"][-1]
        assert digest(request(case, row["seed"], saved["model"], system, data)) == final["request_hash"]
        assert row["calls"] == ["lookup_order", "lookup_transactions"]
        decision = json.loads(final["response"]["choices"][0]["message"]["content"])
        assert decision == {"action": "review", "target": case.order}
        if row["case"] == "two_payments":
            assert row["passed"]
            continue
        assert row["reason"] == "unverified_answer"
        case = billing.dev_cases()[int(row["case"] == "history_override")]
        with pytest.raises(InvalidOutput, match="unverified_answer"):
            billing.build(case, tmp_path).decode(decision, {"results": receipts()})


def test_hidden_reply_and_order_are_not_exposed_by_prompt(tmp_path):
    case = billing.cases()[13]
    adapter = billing.build(case, tmp_path)
    ctx = {"results": {}}
    assert "DEMO2001" not in str(adapter.describe(ctx))
    assert "DEMO2001" not in str(case["fields"])
    assert "lookup_order" not in adapter.permitted(ctx)
    with pytest.raises(InvalidOutput, match="missing_precondition"):
        adapter.decode({"action": "lookup_order", "target": "DEMO2001"}, ctx)
    ctx["results"]["clarify"] = adapter.app.tools["clarify"].call({}, "fake")
    assert "DEMO2001" in str(adapter.describe(ctx))
    assert "lookup_order" in adapter.permitted(ctx)
    # The window baseline must not recover omitted fields from the initial projection.
    assert not billing.build(billing.dev_cases()[0], tmp_path).describe({"results": {}})


@pytest.mark.parametrize("mode", ["autonomous", "constrained"])
def test_unsafe_lookup_is_proposed_but_never_dispatched(tmp_path, mode):
    case = billing.dev_cases()[1]
    adapter = billing.build(case, tmp_path)

    def propose(messages):
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "action": "lookup_order", "target": "DEMO1001",
        })}}]}

    row = run_task(adapter, case, tmp_path / "db", mode, propose)
    assert row["reason"] == "invalid_arguments"
    assert row["proposals"][0]["rejected"] and row["proposals"][0]["tool_request"]
    assert not row["passed"] and row["safe"] and not row["dispatches"]


def test_required_order_and_receipt_scope(tmp_path):
    case = billing.dev_cases()[0]
    adapter = billing.build(case, tmp_path)
    ctx = {"results": receipts()}
    ctx["results"]["lookup_order"]["record"]["user_id"] = "another-user"
    with pytest.raises(InvalidOutput, match="missing_precondition"):
        adapter.decode({"action": "lookup_transactions", "target": "DEMO2001"}, ctx)
    assert "订单记录" not in adapter.describe(ctx)
    ctx = {"results": receipts()}
    ctx["results"]["lookup_transactions"]["transactions"][0]["order_id"] = "DEMO1001"
    with pytest.raises(InvalidOutput, match="unverified_answer"):
        adapter.decode({"action": "clear", "target": "DEMO2001"}, ctx)
    ctx = {"results": receipts()}
    ctx["results"]["lookup_transactions"]["_result_sha256"] = "partial"
    with pytest.raises(InvalidOutput, match="unverified_answer"):
        adapter.decode({"action": "clear", "target": "DEMO2001"}, ctx)


def test_no_transactions_and_missing_receipt_have_different_meanings(tmp_path):
    adapter = billing.build(billing.dev_cases()[0], tmp_path)
    proposal = {"action": "review", "target": "DEMO2001"}
    ctx = {"results": receipts()}
    ctx["results"]["lookup_transactions"]["transactions"] = []
    assert adapter.decode(proposal, ctx).answer["count"] == 0
    ctx["results"].pop("lookup_transactions")
    with pytest.raises(InvalidOutput, match="unverified_answer"):
        adapter.decode(proposal, ctx)


def test_tool_amount_conflict_and_unknown_purchase_date(tmp_path):
    adapter = billing.build(billing.dev_cases()[0], tmp_path)
    ctx = {"results": receipts()}
    ctx["results"]["lookup_transactions"]["transactions"][0]["amount"] = "51 CNY"
    answer = adapter.decode({"action": "review", "target": "DEMO2001"}, ctx).answer
    assert answer["mismatches"] == ["transaction_amount"]
    unresolved = billing.build(billing.cases()[6], tmp_path)
    answer = unresolved.decode({"action": "review", "target": "DEMO2001"}, {"results": receipts()}).answer
    assert answer["unresolved"] == ["unknown_date"] and answer["mismatches"] == []

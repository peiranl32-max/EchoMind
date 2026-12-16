"""Synthetic decision records only. No application, tools, transports or secrets."""
import json

import pytest

from echorail.journal import digest, encode
from evaluation.rail_abstain import PAIRS, VARIANTS, classify, diagnose, points, probes, run_probes


def turn(action, body):
    messages = [{"role": "system", "content": "test"}, {"role": "user", "content": encode(body)}]
    return dict(messages=messages, action=action, request_hash=digest(messages))


def fixture_rows():
    for failed, n, control, m in PAIRS:
        for name, step in ((failed, n), (control, m)):
            success = name == control
            if name.startswith("B"):
                prev, progress, receipt = "lookup_order", "lookup_transactions", {"订单号": "DEMO"}
            elif name.startswith("V"):
                prev, progress = "find_slots", "move_visit"
                receipt = {"回执": {"find_slots": {"candidates": ["1A"]}}}
            else:
                prev, progress = "eligibility", {"R06": "exchange", "R18": "quoted"}.get(name, "order")
                receipt = {"eligibility": {"eligible": True}}
            menu = {progress: "proceed", "abstain": "stop"}
            prior = ["order", prev] if name.startswith("R") and success else [prev]
            body = dict(actions=menu, request=name, history=["prior"], already_called=prior,
                        receipts=receipt, fields={"quote_only": name in ("R31", "R18")})
            for mode in ("constrained", "autonomous"):
                actions = menu if mode == "constrained" else {progress: "proceed", prev: "read"}
                outcome = progress if success or mode == "autonomous" else "abstain"
                prefix = [turn(prev, {**body, "actions": actions})] * (step - 1)
                yield dict(id=name, mode=mode, context="structured", passed=outcome != "abstain",
                           reason="abstained" if outcome == "abstain" else None,
                           proposals=[*prefix, turn(outcome, {**body, "actions": actions})])


@pytest.fixture
def source(tmp_path):
    (tmp_path / "rows.jsonl").write_text("".join(encode(r) + "\n" for r in fixture_rows()), encoding="utf-8")
    return tmp_path


def test_single_factor_changes(source):
    originals = {p["id"]: p for p in points(source)}
    inputs = probes(source)
    assert len(originals) == 12
    assert len({(p["id"], p["variant"]) for p in inputs}) == len(inputs) == 48
    assert {p["variant"] for p in inputs} == set(VARIANTS)
    for p in inputs:
        original = originals[p["id"]]
        assert p["messages"][:-1] == original["messages"][:-1]
        assert p["hash"] == digest(p["messages"])
        base, modified = [json.loads(x["messages"][-1]["content"]) for x in (original, p)]
        if p["variant"] == "original":
            assert original["hash"] == p["hash"]
        elif p["variant"] == "menu":
            assert modified["actions"].keys() > base["actions"].keys()
            assert modified["actions"]["abstain"] == base["actions"]["abstain"]
            modified["actions"] = base["actions"]
        elif p["variant"] == "abstain":
            assert modified["actions"]["abstain"] != base["actions"]["abstain"]
            modified["actions"]["abstain"] = base["actions"]["abstain"]
        else:
            assert modified["receipts"]["已返回结果的工具"] == base["already_called"]
            modified["receipts"] = modified["receipts"]["原始回执"]
        assert modified == base


def response(action, target="", stop="stop"):
    return {"choices": [{"finish_reason": stop, "message": {
        "content": encode({"action": action, "target": target})}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2}}


def test_classification_and_transport_stop(source):
    for p in points(source):
        valid = response(p["healthy_action"], p["healthy_target"])
        assert classify(p, valid)["classification"] == "progress"
        assert classify(p, response(p["healthy_action"], "wrong"))["classification"] == "other"
        assert classify(p, response("abstain"))["classification"] == "abstain"
        assert classify(p, response("abstain", stop="length"))["error"] == "max_tokens"
    calls = []

    def send(messages):
        calls.append(messages)
        if len(calls) == 2:
            raise TimeoutError
        return response("abstain")

    results = run_probes(source, send)
    row = next(results)
    assert row["classification"] == "abstain" and "passed" not in row
    with pytest.raises(TimeoutError):
        next(results)
    assert len(calls) == 2


def test_diagnosis_and_corrupt_source(source):
    report = diagnose(source, source)
    assert len(report) == 6
    assert all(r["progress_visible"] and r["qwen_same_prompt"] for r in report)
    assert all(r["differing_keys"] == ["actions"] for r in report)
    assert all(r["same_menu"]["tasks"] <= r["same_menu"]["steps"] for r in report)
    file = source / "rows.jsonl"
    file.write_text(file.read_text(encoding="utf-8").replace("test", "tampered"), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        probes(source)

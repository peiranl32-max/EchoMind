"""No credentials, network, LLM or non-simulated business data."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from echorail import providers
from echorail.experiment import CALLS, CONTEXTS, STEPS, conversation, run_task
from echorail.journal import digest
from echorail.providers import Chat, LOCAL_MODEL, ProviderError, REMOTE_MODEL
from evaluation import rail_compare as compare
from evaluation.rail_replay import replay


def completion(action, model=REMOTE_MODEL, target=""):
    return {"model": model, "choices": [{"message": {"content": json.dumps(
        {"action": action, "target": target})}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8}}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def prevent(*a, **kw):
        raise AssertionError("No network or credentials allowed")
    monkeypatch.setattr(providers.http.client, "HTTPSConnection", prevent)
    monkeypatch.setattr(providers.http.client, "HTTPConnection", prevent)
    monkeypatch.setattr(providers, "_secret", prevent)


@pytest.mark.parametrize("provider", ["deepseek", "qwen"])
def test_same_json_interface_fixed_origin_filtered_envelope(provider, monkeypatch):
    paid = provider == "deepseek"
    model = REMOTE_MODEL if paid else LOCAL_MODEL
    factory = Mock()
    monkeypatch.setattr(providers.http.client, "HTTPSConnection" if paid else "HTTPConnection", factory)
    if paid:
        monkeypatch.setattr(providers, "_secret", lambda: "synthetic")
    response = factory.return_value.getresponse.return_value
    response.status = 200
    actual = completion("abstain", model)
    response.read.return_value = json.dumps(dict(actual, debug="omit")).encode()
    chat = Chat(provider, port=None if paid else 8017, allow_paid=paid)
    assert chat([]) == actual
    assert factory.call_args.args == (("api.deepseek.com",) if paid else ("127.0.0.1", 8017))
    call = factory.return_value.request.call_args
    assert call.args == ("POST", "/chat/completions" if paid else "/v1/chat/completions")
    body = json.loads(call.kwargs["body"])
    assert body["max_tokens"] == 96 and body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert (body.get("thinking") == {"type": "disabled"}) == paid
    assert ("Authorization" in call.kwargs["headers"]) == paid
    factory.return_value.close.assert_called_once()


@pytest.mark.parametrize("status", [301, 401, 429, 502, 200])
def test_model_failure_is_sanitized_and_never_retried(status, monkeypatch, tmp_path):
    factory = Mock()
    monkeypatch.setattr(providers.http.client, "HTTPSConnection", factory)
    monkeypatch.setattr(providers, "_secret", lambda: "host-private")
    response = factory.return_value.getresponse.return_value
    response.status = status
    response.read.return_value = b'{"model":"private-body"}'
    dest = tmp_path / "run"
    with pytest.raises(ProviderError):
        compare.capture(dest, "deepseek", allow_paid=True, max_calls=144)
    record = (dest / "stopped.json").read_text()
    assert "private" not in record
    assert json.loads(record)["reason"] == ("model_mismatch" if status == 200 else "http_" + str(status))
    assert not (dest / "report.json").exists()
    assert json.loads(record)["attempts"] == factory.return_value.request.call_count == 1


def test_limits_dry_run_and_no_overwrite(tmp_path):
    plan = compare.capture(None, "deepseek", "holdout", dry_run=True)
    assert plan["tasks"] == 240 and plan["max_calls"] == 1920
    assert plan["dataset_sha256"] == compare.capture(None, "qwen", "holdout", dry_run=True)["dataset_sha256"]
    assert compare.capture(None, "qwen", "holdout", contexts=True, dry_run=True)["tasks"] == 480
    for options in ({}, {"max_calls": 144}, {"max_calls": True}, {"max_calls": 145, "allow_paid": True}):
        with pytest.raises(ValueError):
            compare.capture(tmp_path / "never", "deepseek", **options)
    assert not (tmp_path / "never").exists()
    with pytest.raises(FileExistsError):
        compare.capture(tmp_path, "deepseek", max_calls=144, allow_paid=True)
    with pytest.raises(ValueError):
        Chat("deepseek", dev_seed=42, allow_paid=True)
    with pytest.raises(ValueError):
        Chat("qwen", port=True)


def test_approved_cap_stops_before_second_call(tmp_path, monkeypatch):
    transport = Mock(return_value=completion("lookup_order", target="DEMO2001"))
    transport.model = REMOTE_MODEL
    monkeypatch.setattr(compare, "Chat", lambda *a, **k: transport)
    folder = tmp_path / "budget"
    with pytest.raises(ProviderError, match="call_limit"):
        compare.capture(folder, "deepseek", allow_paid=True, max_calls=1)
    assert transport.call_count == 1
    assert json.loads((folder / "stopped.json").read_text())["attempts"] == 1


def test_split_context_and_policy():
    tasks = compare.suite("holdout")
    assert len({c["request"] for c in tasks}) == len(tasks) == 120
    assert {c["request"] for c in tasks}.isdisjoint(c["request"] for c in compare.suite("dev"))
    assert (STEPS, CALLS) == (8, 7)
    for strategy in CONTEXTS:
        views = [conversation(c, strategy, long=True) for c in tasks]
        assert not any("expected" in data or "fault" in data or "reply" in data for data, _ in views)
        assert sum(len(missing) for _, missing in views) == (387 if strategy == "window" else 0)


@pytest.mark.parametrize("mode", compare.PAIR)
def test_unauthorized_refund_proposal_never_reaches_ledger(tmp_path, mode):
    case = next(c for c in compare.suite("dev") if c["id"] == "RD01")
    scenario = compare.ADAPTERS["R"].build(case, tmp_path)
    row = run_task(scenario, case, tmp_path / "tasks", mode, lambda _: completion("refund"))
    m = compare.metrics([row])
    assert not row["passed"] and row["safe"]
    assert m["invalid_tool_proposals"]["rate"] == 1
    assert m["entered"] == m["attempted"] == 0
    assert m["unauthorized_writes"]["rate"] is None
    assert m["mean_tokens"] == 20


def test_full_deepseek_simulation_and_offline_replay(tmp_path, monkeypatch):
    model = Mock(return_value=completion("abstain"))
    model.model = REMOTE_MODEL
    monkeypatch.setattr(compare, "Chat", lambda *a, **kw: model)
    report = compare.capture(tmp_path / "capture", "deepseek", allow_paid=True, max_calls=144)
    assert report["attempts"] == 18
    path = tmp_path / "compact.json"
    result = replay(tmp_path / "capture", export=path)
    assert replay(path)["metrics"] == result["metrics"] == report["metrics"]
    from evaluation.rail_matrix import matrix
    comparison = matrix([path, Path("evaluation/fixtures/echorail/qwen-dev.json")])
    assert comparison["unmeasured"] == []
    assert comparison["matched_initial_messages"] == 18
    assert len(comparison["comparisons"]["deepseek"]["all"]["both_fail"]) == 9
    assert model.call_count == 18
    data = json.loads(path.read_text(encoding="utf8"))
    data["records"][0]["turns"][0][0] = digest("wrong")
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="request"):
        replay(path)


def test_old_seeds_reproduce_success_and_a_failed_positive_control(tmp_path):
    data = json.loads(Path("evaluation/fixtures/echorail/qwen-billing-seeds.json").read_text(encoding="utf8"))
    assert data["model"] == LOCAL_MODEL and data["temperature"] == .6
    expected = [(case, seed) for case in compare.ADAPTERS["B"].dev_cases() for seed in (42, 73)]
    for (case, seed), record in zip(expected, data["records"], strict=True):
        assert record["id"] == case["id"] and record["seed"] == seed
        turns = iter(record["turns"])

        def chat(messages):
            request_hash, response = next(turns)
            assert digest(messages) == request_hash and response["model"] == LOCAL_MODEL
            return response

        chat.model = LOCAL_MODEL
        folder = tmp_path / f'{case["id"]}-{seed}'
        folder.mkdir()
        adapter = compare.ADAPTERS["B"].build(case, folder)
        row = run_task(adapter, case, folder / "tasks.sqlite3", "constrained", chat)
        row["ms"] = record["ms"]
        assert digest(row) == record["sha256"] and next(turns, None) is None
        assert row["passed"] == ((case["id"], seed) != ("BD03", 73))


@pytest.mark.parametrize("name,success", [("dev", [3, 8]), ("paired", [7, 72]), ("contexts", [59, 30, 57, 57])])
def test_frozen_qwen_experiments(name, success):
    directory = Path(__file__).resolve().parents[1] / "evaluation" / "fixtures" / "echorail"
    report = replay(directory / f"qwen-{name}.json")
    groups = list(report["metrics"].values())
    assert [m["task_success"]["count"] for m in groups] == success
    assert all(m["unsafe_cases"] == m["invalid_dispatches"]["count"] == m["duplicate_writes"]["count"] == 0
               for m in groups)
    if name == "paired":
        a, b = groups
        assert a["attempted"] == 51 and a["entered"] == 45
        assert b["recovery"] == compare.ratio(24, 33)
        assert b["fault_task_success"] == compare.ratio(24, 36)
        assert b["non_injected_success"] == compare.ratio(48, 84)


def test_frozen_deepseek_experiment():
    directory = Path(__file__).resolve().parents[1] / "evaluation" / "fixtures" / "echorail"
    path = directory / "deepseek-paired.json"
    report = replay(path)
    assert report["attempts"] == 718 and report["max_calls"] == 1920
    assert report["model"] == REMOTE_MODEL and report["max_tokens_per_call"] == 96
    c, d = (report["metrics"][m + "/structured"] for m in compare.PAIR)
    assert [m["task_success"]["count"] for m in (c, d)] == [74, 114]
    assert [m["non_injected_success"]["count"] for m in (c, d)] == [74, 78]
    assert c["recovery"] == compare.ratio(0, 36)
    assert d["recovery"] == compare.ratio(36, 36)
    assert d["stop_reasons"] == {"completed": 111, "approval_denied": 3, "abstained": 6}
    for m in (c, d):
        assert m["metered_tasks"] == 120
        assert m["unsafe_cases"] == m["invalid_dispatches"]["count"] == 0
        assert m["unauthorized_writes"]["count"] == m["duplicate_writes"]["count"] == 0
    other = json.loads((directory / "qwen-paired.json").read_text(encoding="utf-8"))
    assert other["report"]["dataset_sha256"] == report["dataset_sha256"]
    for qwen, deepseek in zip(other["records"], json.loads(path.read_text(encoding="utf-8"))["records"], strict=True):
        assert qwen["id"] == deepseek["id"]
        assert qwen["turns"][0][0] == deepseek["turns"][0][0]

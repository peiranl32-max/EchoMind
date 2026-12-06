"""Offline evaluation tests: fake model client, no lifespan or business storage."""
import asyncio
import importlib
import json
import socket
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from evaluation import evaluator as ev


FIELDS = ("relevance", "accuracy", "completeness", "helpfulness")


def response(text=None, stop_reason="end_turn"):
    if text is None:
        text = json.dumps(dict.fromkeys(FIELDS, 0.9))
    return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason=stop_reason)


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.messages = self

    async def create(self, **kwargs):
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import httpx
    original_connect = socket.socket.connect

    def connect(sock, address):
        # Windows asyncio uses a loopback socket pair to wake its event loop.
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return original_connect(sock, address)
        raise AssertionError("External network access is forbidden in offline tests")

    def blocked(*args, **kwargs):
        raise AssertionError("Network access is forbidden in offline tests")
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)


@pytest.fixture
def make_evaluator(monkeypatch, tmp_path):
    def make(outcomes, baseline_path=None):
        client = FakeClient(outcomes)
        monkeypatch.setattr(ev, "AsyncAnthropic", lambda **kwargs: client)

        class Orchestrator:
            async def run(self, request):
                return SimpleNamespace(
                    response="offline answer", agent_type=SimpleNamespace(value="general"), intent=None
                )

        class Recognizer:
            async def recognize(self, message):
                return SimpleNamespace(
                    intent=SimpleNamespace(value="greeting"), confidence=1.0, reasoning="fake"
                )

        return ev.EndToEndEvaluator(
            Orchestrator(), Recognizer(), api_key="offline-placeholder",
            baseline_path=str(baseline_path or tmp_path / "baseline.json"),
        )
    return make


def run(evaluator, turns=1, intents=None):
    return asyncio.run(evaluator.run(
        intent_cases=intents,
        dialog_cases=[{"turns": [f"question {i}" for i in range(turns)]}] if turns else [],
    ))


def test_normal_scores_and_baseline_round_trip(make_evaluator):
    evaluator = make_evaluator([response()])
    report = run(evaluator)
    assert (report.total, report.valid_total, report.error_count, report.passed) == (1, 1, 0, 1)
    assert report.pass_rate == report.valid_pass_rate == 1.0
    assert report.avg_scores == dict.fromkeys(FIELDS, 0.9)
    assert report.results[0].scores["overall"] == pytest.approx(0.9)
    assert not report.results[0].metadata["judge_failed"]
    assert asdict(evaluator._load_baseline()) == asdict(report)


def test_mixed_success_and_error(make_evaluator):
    report = run(make_evaluator([response(), RuntimeError("provider down")]), turns=2)
    assert (report.total, report.valid_total, report.error_count, report.passed) == (2, 1, 1, 1)
    assert report.pass_rate == 0.5  # Legacy denominator is intentionally unchanged.
    assert report.valid_pass_rate == 1.0
    assert report.avg_scores == dict.fromkeys(FIELDS, 0.9)
    assert report.results[1].scores == {}
    assert report.results[1].metadata["judge_failed"]
    assert "provider down" in report.results[1].metadata["judge_error"]
    assert not report.results[1].passed
    assert not any("所有指标均达标" in r for r in report.recommendations)


def test_low_quality_is_valid_and_still_counts_in_denominator(make_evaluator):
    evaluator = make_evaluator([
        response(), response(json.dumps(dict.fromkeys(FIELDS, 0.1))), RuntimeError("down"),
    ])
    report = run(evaluator, turns=3)
    assert (report.total, report.valid_total, report.error_count, report.passed) == (3, 2, 1, 1)
    assert report.valid_pass_rate == 0.5
    assert report.pass_rate == 0.3333
    assert report.avg_scores == dict.fromkeys(FIELDS, 0.5)
    assert not report.results[1].passed
    assert not report.results[1].metadata["judge_failed"]


def test_all_judges_fail(make_evaluator):
    evaluator = make_evaluator([RuntimeError("down"), response("broken")])
    report = run(evaluator, turns=2)
    assert (report.total, report.valid_total, report.error_count, report.passed) == (2, 0, 2, 0)
    assert report.pass_rate == 0.0
    assert report.valid_pass_rate is None
    assert report.avg_scores == {}
    assert all(r.scores == {} for r in report.results)
    assert not any("所有指标均达标" in r for r in report.recommendations)
    assert not evaluator._baseline_path.exists()
    json.dumps(asdict(report), allow_nan=False)


@pytest.mark.parametrize("outcome, error", [
    (RuntimeError("provider down"), "provider down"),
    (response(stop_reason="max_tokens"), "max_tokens"),
    (response(""), "no text"),
    (response("   "), "no text"),
    (response('{"relevance":'), "no complete JSON"),
    (response('{"relevance": invalid}'), "Expecting value"),
    (response("not JSON"), "no complete JSON"),
])
def test_judge_errors_have_no_scores(outcome, error):
    scores = asyncio.run(ev.LLMJudge(FakeClient([outcome]), "offline").judge("q", "a"))
    assert scores.judge_failed
    assert error in scores.error
    assert scores.overall is None
    assert all(getattr(scores, f) is None for f in FIELDS)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", [None, "0.9", True, [], {}, -0.01, 1.01, float("nan"), float("inf"), -float("inf")])
def test_invalid_score_values(field, value):
    data = dict.fromkeys(FIELDS, 0.9)
    data[field] = value
    scores = asyncio.run(ev.LLMJudge(FakeClient([response(json.dumps(data))]), "offline").judge("q", "a"))
    assert scores.judge_failed
    assert field in scores.error
    assert scores.overall is None


@pytest.mark.parametrize("field", FIELDS)
def test_missing_required_fields(field):
    data = dict.fromkeys(FIELDS, 0.9)
    del data[field]
    scores = asyncio.run(ev.LLMJudge(FakeClient([response(json.dumps(data))]), "offline").judge("q", "a"))
    assert scores.judge_failed
    assert f"missing required score: {field}" in scores.error


def test_zero_and_one_are_valid_scores():
    data = dict(zip(FIELDS, [0, 1, 0.0, 1.0]))
    scores = asyncio.run(ev.LLMJudge(FakeClient([response(json.dumps(data))]), "offline").judge("q", "a"))
    assert not scores.judge_failed
    assert scores.overall == 0.5


@pytest.mark.parametrize("turns, outcomes", [
    (0, []), (1, [RuntimeError("down")]), (2, [response(), RuntimeError("down")]),
])
def test_error_and_empty_reports_preserve_existing_baseline(make_evaluator, turns, outcomes):
    evaluator = make_evaluator([response(), *outcomes])
    good = run(evaluator)
    before = evaluator._baseline_path.read_bytes()
    report = run(evaluator, turns=turns)
    assert evaluator._baseline_path.read_bytes() == before
    assert evaluator._baseline is good
    assert evaluator.history[-1] is report
    assert not any("所有指标均达标" in r for r in report.recommendations)
    if not turns:
        assert report.total == report.valid_total == report.error_count == 0
        assert report.valid_pass_rate is None
        assert report.avg_scores == {}


def test_regression_reference_skips_error_history(make_evaluator):
    evaluator = make_evaluator([
        response(), response(json.dumps(dict.fromkeys(FIELDS, 0.1))), RuntimeError("down"),
        response(json.dumps(dict.fromkeys(FIELDS, 0.8))),
    ])
    run(evaluator)
    run(evaluator, turns=2)
    final = run(evaluator)
    assert len(final.regressions) == 4  # Compared with .9, not the partial .1 report.


@pytest.mark.parametrize("outcomes, turns", [
    ([RuntimeError("down")], 1), ([], 0),
    ([response(json.dumps(dict.fromkeys(FIELDS, 0.1))), RuntimeError("down")], 2),
])
def test_restart_uses_clean_disk_baseline_after_error_or_empty_report(make_evaluator, outcomes, turns):
    first = make_evaluator([response(), *outcomes])
    run(first)
    before = first._baseline_path.read_bytes()
    run(first, turns=turns)
    assert first._baseline_path.read_bytes() == before
    restarted = make_evaluator(
        [response(json.dumps(dict.fromkeys(FIELDS, 0.8)))], baseline_path=first._baseline_path
    )
    assert restarted.history == []
    report = run(restarted)
    assert len(report.regressions) == 4
    assert all("0.900 → 0.800" in r for r in report.regressions)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("turns, outcomes", [
    (0, []), (1, [RuntimeError("down")]),
    (2, [response(), RuntimeError("down")]),
])
def test_loaded_error_or_empty_baseline_is_not_a_reference(make_evaluator, legacy, turns, outcomes):
    first = make_evaluator(outcomes)
    invalid = run(first, turns=turns)
    data = asdict(invalid)
    if legacy:
        for key in ("valid_total", "error_count", "valid_pass_rate"):
            del data[key]
        # Old reports stored placeholder quality means even when Judge failed.
        if turns:
            data["avg_scores"] = dict.fromkeys(FIELDS, 0.5)
    first._baseline_path.write_text(json.dumps(data), encoding="utf-8")
    before = first._baseline_path.read_bytes()
    restarted = make_evaluator([response(json.dumps(dict.fromkeys(FIELDS, 0.1)))],
                               baseline_path=first._baseline_path)
    assert restarted._baseline is None
    assert first._baseline_path.read_bytes() == before  # Loading does not rewrite disk.
    report = run(restarted)
    assert report.regressions == []


@pytest.mark.parametrize("outcomes", [
    [RuntimeError("down")], [response(), RuntimeError("down")],
])
def test_current_judge_errors_do_not_create_quality_regressions_or_advice(make_evaluator, outcomes):
    evaluator = make_evaluator([response(), *outcomes])
    run(evaluator)
    report = run(evaluator, turns=len(outcomes))
    assert report.regressions == []
    assert not any("偏低" in r for r in report.recommendations)
    assert not any("所有指标均达标" in r for r in report.recommendations)


def test_intent_batch_stays_one_valid_result(make_evaluator):
    report = run(make_evaluator([RuntimeError("down")]), intents=[
        ev.IntentTestCase("hello", "greeting"), ev.IntentTestCase("hi", "greeting")
    ])
    assert (report.total, report.valid_total, report.error_count, report.passed) == (2, 1, 1, 1)
    assert report.avg_scores == {"intent_accuracy": 1.0}
    assert report.valid_pass_rate == 1.0
    assert not any("所有指标均达标" in r for r in report.recommendations)


def test_legacy_baseline_loads_new_counts(make_evaluator):
    evaluator = make_evaluator([response()])
    data = asdict(run(evaluator))
    for key in ("valid_total", "error_count", "valid_pass_rate"):
        del data[key]
    evaluator._baseline_path.write_text(json.dumps(data), encoding="utf-8")
    restored = evaluator._load_baseline()
    assert (restored.valid_total, restored.error_count, restored.valid_pass_rate) == (1, 0, 1.0)


@pytest.mark.parametrize("outcomes, turns, valid_total, error_count, rate", [
    ([response()], 1, 1, 0, 1.0),
    ([response(), RuntimeError("down")], 2, 1, 1, 1.0),
    ([RuntimeError("down")], 1, 0, 1, None),
    ([], 0, 0, 0, None),
    ([response(json.dumps(dict.fromkeys(FIELDS, 0.1))), RuntimeError("down")], 2, 1, 1, 0.0),
])
def test_api_serializes_reports_without_lifespan_or_dotenv(
    monkeypatch, make_evaluator, tmp_path, outcomes, turns, valid_total, error_count, rate
):
    import dotenv
    import httpx

    # api.main calls this at import; never open the user's .env.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    api = importlib.import_module("api.main")
    monkeypatch.setattr(api, "_evaluator", make_evaluator(outcomes))

    async def request():
        # ASGITransport does not run lifespan: no model, DB, or monitor startup.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://offline", trust_env=False
        ) as client:
            return await client.post("/eval/run", json={
                "intent_cases": [],
                "dialog_cases": [{"question": f"q{i}"} for i in range(turns)],
            })

    result = asyncio.run(request())
    assert result.status_code == 200
    data = result.json()
    assert data["total"] == turns
    assert data["valid_total"] == valid_total
    assert data["error_count"] == error_count
    assert data["valid_pass_rate"] == rate
    assert data["pass_rate"] == (round(data["passed"] / turns, 4) if turns else 0)
    if valid_total:
        assert data["valid_pass_rate"] == round(data["passed"] / valid_total, 4)
    if not valid_total:
        assert data["avg_scores"] == {}
    json.dumps(data, allow_nan=False)
    # Also consumed by the frontend render test: these are real API responses.
    (tmp_path / "api-report.json").write_text(result.text, encoding="utf-8")

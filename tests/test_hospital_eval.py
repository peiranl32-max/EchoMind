import json

import httpx
import pytest

from evaluation import hospital_eval


def test_hospital_eval_fixture_stays_within_call_budget():
    cases, sha256, chats = hospital_eval.read_cases()
    assert len(cases) == 16
    assert len(sha256) == 64
    assert chats == 17
    assert sum(hospital_eval.step_budget(step) for case in cases for step in case["steps"]) <= hospital_eval.MAX_MODEL_CALLS


@pytest.mark.parametrize("url", [
    "https://deepseek.example",
    "http://127.0.0.1:8012",
    "http://127.0.0.1@outside.example:8015",
    "http://127.0.0.1:8015/private",
])
def test_hospital_eval_requires_an_isolated_local_endpoint(url):
    with pytest.raises(ValueError):
        hospital_eval.endpoint(url)


def test_hospital_eval_live_failure_persists_first_evidence_and_stops(tmp_path, monkeypatch):
    fixed = [
        {"id": "H01", "steps": [{"op": "chat", "message": "怎么退号？", "live_ok": True}]},
        {"id": "H02", "steps": [{"op": "chat", "message": "怎么改期？", "live_ok": True}]},
    ]
    monkeypatch.setattr(hospital_eval, "read_cases", lambda: (fixed, "fixture", 2))
    sent = []

    def handle(request):
        sent.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200, json={"mode": "integrated", "simulation": True, "chat_provider": "deepseek"})
        if request.url.path == "/catalog":
            return httpx.Response(200, json={"today": "2026-12-11"})
        if request.url.path == "/sessions":
            return httpx.Response(201, json={"session_id": "private-id"})
        return httpx.Response(200, json={
            "message": "已改用本地指南。",
            "trace": [{"stage": "model", "status": "unavailable", "http_status": 503,
                       "model_calls": 1, "error": "private exception"}],
        })

    path = tmp_path / "new.jsonl"
    with httpx.Client(base_url="http://127.0.0.1:8015", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ValueError, match="Provider does not match"):
            hospital_eval.run(client, path, live=False)
        assert sent == ["/health"]
        summary = hospital_eval.run(client, path, live=True)
        assert summary["model_calls_observed"] == 1
        assert summary["unverified"] == ["H01", "H02"]
        assert len([url for url in sent if url.endswith("/chat")]) == 1

    text = path.read_text(encoding="utf-8")
    assert "private-id" not in text and "private exception" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert [row["event"] for row in rows] == ["start", "request", "result", "summary"]
    assert rows[2]["evidence"]["trace"][0]["http_status"] == 503


def test_hospital_eval_requires_complete_composition_not_just_citations():
    partial = {
        "message": "回答格式校验未通过，本次未能提供完整答复。",
        "citations": [{"id": "availability"}, {"id": "cancel"}],
        "trace": [
            {"stage": "route", "supporting_agents": ["availability"], "actual_agents": ["booking", "availability"]},
            {"stage": "protocol", "status": "validation_failed", "response_complete": False},
            {"stage": "compose", "status": "partial", "response_complete": False},
        ],
    }
    expected = {"op": "chat", "composer": True, "guides": ["availability", "cancel"]}
    actual = hospital_eval.evidence(partial, hospital_eval.trace_of(partial))
    assert set(hospital_eval.checks(expected, actual, False)) == {
        "composer", "visible_answer", "response_complete",
    }


@pytest.mark.parametrize("provider_failure", [True, False])
def test_evaluation_releases_its_booking_after_provider_failure_or_confirm_timeout(tmp_path, monkeypatch,
                                                                                 provider_failure):
    fixed = [{"id": "H01", "steps": [
        {"op": "confirm", "data": {"slot_id": "example"}, "appointment": "confirmed"},
        {"op": "chat", "message": "查询退号规则"},
    ]}]
    monkeypatch.setattr(hospital_eval, "read_cases", lambda: (fixed, "fixture", 1))
    sent = []
    session = "/sessions/private-owned"
    appointment = {"id": "private-booking", "status": "confirmed"}

    def handle(request):
        sent.append((request.method, request.url.path))
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"mode": "integrated", "simulation": True, "chat_provider": "deepseek"})
        if path == "/catalog":
            return httpx.Response(200, json={"today": "2026-12-11"})
        if path == "/sessions":
            return httpx.Response(201, json={"session_id": "private-owned"})
        if path == session + "/confirm":
            if not provider_failure:
                raise httpx.ReadTimeout("confirmation committed but response lost", request=request)
            return httpx.Response(200, json={"appointment": appointment})
        if path == session + "/chat":
            return httpx.Response(200, json={
                "trace": [{"stage": "model", "status": "unavailable", "model_calls": 1, "http_status": 503}],
            })
        if path == session:
            return httpx.Response(200, json={"appointment": appointment})
        if path == session + "/cancel":
            assert json.loads(request.content) == {"booking_id": "private-booking"}
            appointment["status"] = "cancelled"
            raise httpx.ReadTimeout("cancellation committed but response lost", request=request)
        pytest.fail("unexpected request")

    output = tmp_path / "failed.jsonl"
    with httpx.Client(base_url="http://127.0.0.1:8015", transport=httpx.MockTransport(handle)) as client:
        summary = hospital_eval.run(client, output, live=True)
    assert summary["model_calls_observed"] == int(provider_failure)
    expected_stop = "Provider unavailable" if provider_failure else "ReadTimeout"
    assert summary["stopped"]["reason"].startswith(expected_stop)
    assert sent.count(("POST", session + "/cancel")) == 1
    assert sent[-3:] == [("GET", session), ("POST", session + "/cancel"), ("GET", session)]
    text = output.read_text(encoding="utf-8")
    assert "private-" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert next(row for row in rows if row["event"] == "cleanup")["status"] == "ok"
    assert sent.count(("POST", session + "/confirm")) == 1


def test_evaluation_preserves_calls_when_cleanup_itself_cannot_verify(tmp_path, monkeypatch):
    fixed = [{"id": "H01", "steps": [
        {"op": "confirm", "data": {"slot_id": "example"}, "appointment": "confirmed"},
        {"op": "chat", "message": "查询退号规则"},
    ]}]
    monkeypatch.setattr(hospital_eval, "read_cases", lambda: (fixed, "fixture", 1))

    def handle(request):
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"mode": "integrated", "simulation": True, "chat_provider": "deepseek"})
        if path == "/catalog":
            return httpx.Response(200, json={"today": "2026-12-11"})
        if path == "/sessions":
            return httpx.Response(201, json={"session_id": "private-owned"})
        if path.endswith("/confirm"):
            return httpx.Response(200, json={"appointment": {"id": "private-booking", "status": "confirmed"}})
        if path.endswith("/chat"):
            return httpx.Response(200, json={
                "message": "退号指南", "response_complete": True,
                "trace": [{"stage": "model", "status": "ok", "model_calls": 1}],
            })
        return httpx.Response(503)

    output = tmp_path / "failed.jsonl"
    with httpx.Client(base_url="http://127.0.0.1:8015", transport=httpx.MockTransport(handle)) as client:
        summary = hospital_eval.run(client, output, live=True)
    assert summary["model_calls_observed"] == 1
    assert summary["stopped"]["reason"] == "Could not verify cleanup of an evaluation appointment"
    assert summary["unverified"] == ["H01"]

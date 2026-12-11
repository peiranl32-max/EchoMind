import json
from contextlib import asynccontextmanager
from datetime import date

import httpx
import pytest
from anthropic import AsyncAnthropic
from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from evaluation import hospital_eval
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking
from workflows.hospital_navigation import get_guide


def test_hospital_eval_fixture_stays_within_call_budget():
    cases, sha256, chats = hospital_eval.read_cases()
    assert len(cases) == 20
    assert len(sha256) == 64
    assert chats == 23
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


def test_hospital_eval_requires_actual_framework_and_mcp_evidence():
    route = {"stage": "route", "orchestration_backend": "langgraph", "execution_backend": "langchain",
             "skills": ["hospital_booking"]}
    retrieval = {"stage": "retrieve", "backend": "mcp-stdio", "status": "matched", "source_ids": ["cancel"]}
    assert hospital_eval.integration_failures([route, retrieval, {**retrieval, "source_ids": ["availability"]}]) == []
    assert hospital_eval.integration_failures([route, retrieval]) == ["mcp_retrieval"]
    assert hospital_eval.integration_failures([
        {**route, "skills": []}, retrieval, {**retrieval, "status": "unavailable"},
    ]) == ["dynamic_skill_selection", "mcp_retrieval"]


def test_offline_malformed_provider_output_keeps_booking_and_verifiable_canonical_citation():
    attempts = []

    def provide(request):
        payload = json.loads(request.content)
        attempts.append(payload)
        assert payload["max_tokens"] == 256
        assert "DO-NOT-SEND" not in request.content.decode()
        return httpx.Response(200, json={
            "id": "msg_offline", "type": "message", "role": "assistant", "model": "deepseek-flash",
            "content": [{"type": "text", "text": '{"format":"echomind.reply.v1","summary":"untrusted-json"'}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 50, "output_tokens": 14},
        })

    sdk = AsyncAnthropic(api_key="offline", base_url="https://offline.invalid", max_retries=0,
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(provide)))
    guide = get_guide("cancel")
    agents = HospitalAgents(lambda _, intent: [get_guide(intent)], integrated=True, deepseek_client=sdk)
    booking = HospitalBooking(today=date(2026, 12, 11))

    @asynccontextmanager
    async def lifespan(_):
        async with sdk:
            yield

    with TestClient(create_app(booking, agents=agents, lifespan=lifespan)) as client:
        session = "/sessions/" + client.post("/sessions").json()["session_id"]
        slots = client.post(session + "/search", json={
            "campus": "east", "department": "dental", "date": "2026-12-11",
        }).json()["slots"]
        slot = next(item["id"] for item in slots if item["remaining"] > 0)
        assert client.post(session + "/select", json={"slot_id": slot}).status_code == 200
        confirmed = client.post(session + "/confirm", json={"slot_id": slot}).json()["appointment"]
        response = client.post(session + "/chat", json={"message": "请问怎么退号？ DO-NOT-SEND"})
        assert response.status_code == 200, response.text
        raw = response.json()
        trace = hospital_eval.trace_of(raw)
        model = next(step for step in trace if step["stage"] == "model")
        assert model["backend"] == "langchain"
        assert model["status"] == "invalid_response"
        assert len(attempts) == hospital_eval.model_calls(trace) == 1
        assert hospital_eval.evidence(raw, trace)["degraded"] is True
        assert raw["response_complete"] is True
        assert raw["appointment"] == confirmed
        assert raw["citations"] == [guide]
        assert all(sentence in raw["message"] for sentence in guide["text"].split("。") if sentence)
        assert "untrusted-json" not in response.text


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

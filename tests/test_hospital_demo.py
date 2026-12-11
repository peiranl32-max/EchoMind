import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import anthropic
import httpx
import pytest
import redis
from redis.asyncio import Redis as AsyncRedis
from anthropic import AsyncAnthropic
from fastapi.testclient import TestClient

from agents.reply_sections import PROTOCOL, materials
from api.hospital_demo import create_app, create_integrated_app
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking
from workflows.hospital_navigation import HospitalGuideSearch, get_guide


@pytest.fixture
def demo():
    with TestClient(create_app(HospitalBooking(today=lambda: date(2026, 12, 11)))) as client:
        yield client


def session(client):
    response = client.post("/sessions")
    assert response.status_code == 201
    return "/sessions/" + response.json()["session_id"]


def search(client, path, **changes):
    catalog = client.get("/catalog").json()
    body = {"campus": catalog["campuses"][0]["id"], "department": catalog["departments"][0]["id"],
            "date": catalog["today"], **changes}
    response = client.post(path + "/search", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_hospital_booking_lifecycle_and_audit_trail(demo):
    path = session(demo)
    report = search(demo, path)
    slot = next(slot for slot in report["slots"] if slot["remaining"] > 0)
    payload = {"slot_id": slot["id"]}
    assert report["agent"] == "availability"
    assert any(item["name"] == "search_slots" for item in report["trace"] if item["stage"] == "tool")

    assert demo.post(path + "/confirm", json=payload).status_code == 409
    selected = demo.post(path + "/select", json=payload).json()
    assert selected["selected_slot"]["id"] == slot["id"]
    assert selected["appointment"] is None

    response = demo.post(path + "/confirm", json=payload)
    assert response.status_code == 200
    confirmed = response.json()
    appointment = confirmed["appointment"]
    assert confirmed["agent"] == "booking"
    assert appointment["status"] == "confirmed"
    assert appointment["slot"]["id"] == slot["id"]
    confirmed_event, = appointment["history"]
    assert confirmed_event["action"] == "confirm"
    assert confirmed_event["from_slot"] is None
    assert confirmed_event["to_slot"]["id"] == slot["id"]
    assert datetime.fromisoformat(confirmed_event["at"]).utcoffset() == timedelta(0)
    assert demo.post(path + "/confirm", json=payload).json()["appointment"] == appointment

    outsider = session(demo)
    assert demo.post(outsider + "/cancel", json={"booking_id": appointment["id"]}).status_code in (404, 409)
    assert demo.get(outsider).json()["appointment"] is None
    remaining = next(s["remaining"] for s in search(demo, outsider)["slots"] if s["id"] == slot["id"])
    assert remaining == slot["remaining"] - 1

    before_cancel = demo.post(path + "/chat", json={"message": "取消预约"}).json()
    assert before_cancel["appointment"]["status"] == "confirmed"
    cancellation = {"booking_id": appointment["id"]}
    cancelled = demo.post(path + "/cancel", json=cancellation)
    assert cancelled.status_code == 200
    cancelled_appointment = cancelled.json()["appointment"]
    assert cancelled_appointment["status"] == "cancelled"
    first, cancelled_event = cancelled_appointment["history"]
    assert first == confirmed_event
    assert cancelled_event["action"] == "cancel"
    assert cancelled_event["from_slot"] == first["to_slot"]
    assert cancelled_event["to_slot"] is None
    repeated = demo.post(path + "/cancel", json=cancellation)
    assert repeated.status_code == 200
    assert repeated.json()["appointment"] == cancelled_appointment
    assert demo.get(path).json()["appointment"] == cancelled_appointment
    assert next(s["remaining"] for s in search(demo, outsider)["slots"] if s["id"] == slot["id"]) == slot["remaining"]


def test_last_slot_is_confirmed_at_most_once_under_contention(demo):
    paths = [session(demo), session(demo)]
    slot = next(slot for slot in search(demo, paths[0])["slots"] if slot["remaining"] == 1)
    search(demo, paths[1])
    for path in paths:
        assert demo.post(path + "/select", json={"slot_id": slot["id"]}).status_code == 200

    def confirm(path):
        return demo.post(path + "/confirm", json={"slot_id": slot["id"]})

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(confirm, paths))
    assert sorted(response.status_code for response in responses) == [200, 409]
    assert next(s["remaining"] for s in search(demo, session(demo))["slots"] if s["id"] == slot["id"]) == 0


def test_multi_turn_date_change_preserves_campus_and_department(demo):
    path = session(demo)
    original = search(demo, path)
    slot = next(s for s in original["slots"] if s["remaining"] > 0)
    assert demo.post(path + "/select", json={"slot_id": slot["id"]}).status_code == 200
    response = demo.post(path + "/chat", json={"message": "那改到明天"})
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["context"] == {**original["context"], "date": "2026-12-12"}
    assert report["selected_slot"] is None
    memory = next(step for step in report["trace"] if step["stage"] == "memory")
    assert memory["changed_fields"] == ["date"]
    assert report["slots"] and all(slot["date"] == "2026-12-12" for slot in report["slots"])
    assert demo.post(path + "/confirm", json={"slot_id": slot["id"]}).status_code == 409

    advice = demo.post(path + "/chat", json={"message": "怎么退号？"}).json()
    assert advice["agent"] == "navigation"
    citation = next(doc for doc in advice["citations"] if doc["id"] == "cancel")
    assert demo.get(citation["href"]).json() == citation
    assert demo.get(path).json()["context"] == report["context"]


def test_full_campus_recommends_only_available_slots_for_the_same_date_and_department(demo):
    path = session(demo)
    initial = search(demo, path)
    assert initial["alternative_slots"] == []

    def fill(report, **context):
        for slot in report["slots"]:
            for _ in range(slot["remaining"]):
                owner = session(demo)
                search(demo, owner, **context)
                payload = {"slot_id": slot["id"]}
                assert demo.post(owner + "/select", json=payload).status_code == 200
                assert demo.post(owner + "/confirm", json=payload).status_code == 200

    fill(initial)
    full = search(demo, path)
    assert all(slot["remaining"] == 0 for slot in full["slots"])
    assert {(slot["campus"], slot["department"], slot["date"], slot["time"], slot["remaining"])
            for slot in full["alternative_slots"]} == {
        ("west", "general", "2026-12-11", "09:00", 2),
        ("west", "general", "2026-12-11", "14:00", 1),
    }
    chat = demo.post(path + "/chat", json={"message": "查号"}).json()
    assert chat["alternative_slots"] == full["alternative_slots"]
    assert {step["name"] for step in chat["trace"] if step["stage"] == "tool"} >= {"search_alternative_slots"}
    suggested = full["alternative_slots"][0]
    assert demo.post(path + "/select", json={"slot_id": suggested["id"]}).status_code == 409
    saved = demo.get(path).json()
    assert saved["context"] == initial["context"]
    assert saved["selected_slot"] is None and saved["appointment"] is None

    west_query = search(demo, path, campus=suggested["campus"])
    assert west_query["alternative_slots"] == []
    assert demo.post(path + "/select", json={"slot_id": suggested["id"]}).status_code == 200
    assert demo.get(path).json()["appointment"] is None
    fill(west_query, campus="west")
    assert search(demo, path)["alternative_slots"] == []


def test_invalid_date_or_scope_request_does_not_change_saved_context(demo):
    path = session(demo)
    original = search(demo, path)["context"]
    for message in ("改到2026-02-30", "改到2026-12-111", "改到2020年12月11日"):
        assert demo.post(path + "/chat", json={"message": message}).status_code == 422
    assert demo.post(path + "/chat", json={"message": "改到明天以外"}).status_code == 422
    advice = demo.post(path + "/chat", json={"message": "我该挂什么科？"}).json()
    assert advice["agent"] == "navigation"
    assert advice["citations"][0]["id"] == "scope"
    assert demo.get(path).json()["context"] == original
    assert demo.get("/sessions/00000000-0000-4000-8000-000000000000").status_code == 404
    assert demo.post(path + "/search", json={**original, "patient_id": "42"}).status_code == 422


def test_agent_runtime_preserves_mutation_success_when_guides_unavailable():
    from workflows.hospital_navigation import HospitalGuideUnavailable

    def unavailable(question, intent):
        raise HospitalGuideUnavailable("测试检索不可用")

    runtime = HospitalAgents(unavailable, retrieval_backend="chromadb")
    with TestClient(create_app(HospitalBooking(today=lambda: date(2026, 12, 11)), agents=runtime)) as client:
        path = session(client)
        slot = next(slot for slot in search(client, path)["slots"] if slot["remaining"] > 0)
        payload = {"slot_id": slot["id"]}
        assert client.post(path + "/select", json=payload).status_code == 200
        response = client.post(path + "/confirm", json=payload)
        assert response.status_code == 200
        result = response.json()
        assert result["appointment"]["status"] == "confirmed"
        assert result["citations"] == []
        assert "已确认" in result["message"]
        steps = {item["stage"]: item for item in result["trace"]}
        assert steps["route"]["runtime"] == "echomind_agent_orchestrator"
        assert steps["retrieve"]["status"] == "unavailable"
        assert steps["protocol"]["status"] == "structured_valid"


@pytest.fixture
def deepseek_browser():
    clients = []

    def demo_with_provider(respond, retrieve=None):
        requests = []
        guide = get_guide("cancel")

        def receive(request):
            assert request.url == "https://api.deepseek.com/anthropic/v1/messages"
            assert request.headers["x-api-key"] == "offline-test-key"
            requests.append(json.loads(request.content))
            return respond()

        sdk = AsyncAnthropic(
            api_key="offline-test-key", base_url="https://api.deepseek.com/anthropic",
            max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(receive)),
        )
        clients.append(sdk)
        runtime = HospitalAgents(retrieve or (lambda *_: [guide]), retrieval_backend="chromadb", deepseek_client=sdk)
        app = create_app(HospitalBooking(today=date(2026, 12, 11)), agents=runtime)
        return TestClient(app), requests, guide

    yield demo_with_provider

    for client in clients:
        asyncio.run(client.close())


def test_deepseek_mode_requires_an_explicit_credential(monkeypatch):
    monkeypatch.setenv("ECHOMIND_HOSPITAL_PROVIDER", "deepseek")
    monkeypatch.setenv("ECHOMIND_HOSPITAL_REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setenv("ECHOMIND_HOSPITAL_CHROMA_HOST", "127.0.0.1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("ECHOMIND_HOSPITAL_DEEPSEEK_KEY_FILE", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-test-key")

    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        create_integrated_app()


@pytest.mark.parametrize("provider", ["local", "deepseek"])
@pytest.mark.parametrize("custom", [False, True])
def test_integrated_provider_uses_configured_file_only_in_deepseek_mode(monkeypatch, tmp_path, provider, custom):
    key_file = tmp_path / "configured-model-secret"
    key_file.write_text("offline-file-test-key\n", encoding="utf-8")
    monkeypatch.setenv("ECHOMIND_HOSPITAL_PROVIDER", provider)
    monkeypatch.setenv("ECHOMIND_HOSPITAL_DEEPSEEK_KEY_FILE", str(key_file))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unused-test-key")
    monkeypatch.setenv("ECHOMIND_HOSPITAL_REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setenv("ECHOMIND_HOSPITAL_CHROMA_HOST", "127.0.0.1")
    if custom:
        monkeypatch.setenv("ECHOMIND_HOSPITAL_MODEL_BASE_URL", "https://models.example.test/anthropic/")
        monkeypatch.setenv("ECHOMIND_HOSPITAL_MODEL", "replacement-default")
        monkeypatch.setenv("ECHOMIND_HOSPITAL_INTENT_MODEL", "replacement-intent")
        monkeypatch.setenv("ECHOMIND_HOSPITAL_BOOKING_MODEL", "replacement-booking")
    monkeypatch.setattr(redis.Redis, "from_url", lambda *_, **__: SimpleNamespace(ping=lambda: True))
    monkeypatch.setattr(AsyncRedis, "from_url", lambda *_, **__: object())
    monkeypatch.setattr(HospitalGuideSearch, "open", lambda **_: SimpleNamespace(retrieve=lambda *_: []))
    monkeypatch.setattr("memory.hospital_memory.HospitalHistoryIndex.open", lambda **_: None)
    monkeypatch.delenv("ECHOMIND_HOSPITAL_ROUTING_LOG_DIR", raising=False)
    @asynccontextmanager
    async def mcp_backend(*_):
        yield SimpleNamespace(protocol_version="offline-test-protocol")

    monkeypatch.setattr("workflows.hospital_navigation.hospital_guide_backend", mcp_backend)
    created = []
    closed = []

    async def close():
        closed.append(True)

    async def unexpected_request(**_):
        pytest.fail("Checking startup must not call the model")

    def create_sdk(**kwargs):
        created.append(kwargs)
        return SimpleNamespace(close=close, messages=SimpleNamespace(create=unexpected_request))

    monkeypatch.setattr(anthropic, "AsyncAnthropic", create_sdk)
    with TestClient(create_integrated_app()) as demo:
        status = demo.get("/health").json()
    assert status["mode"] == "integrated"
    assert status["stack"] == {
        "agent_executor": "langchain", "orchestrator": "langgraph", "knowledge": "mcp-stdio",
        "mcp_protocol_version": "offline-test-protocol", "skills": "dynamic", "routing_journal": "disabled",
    }
    if provider == "local":
        assert "chat_provider" not in status
        assert not created and not closed
    else:
        assert status["chat_provider"] == "deepseek"
        assert status["chat_model"] == ("replacement-default" if custom else "deepseek-flash")
        assert status["chat_role_models"] == (
            {"intent": "replacement-intent", "booking": "replacement-booking"} if custom else {}
        )
        assert len(status["chat_endpoint_sha256"]) == 64
        assert "models.example.test" not in json.dumps(status)
        assert created == [{
            "api_key": "offline-file-test-key",
            "base_url": "https://models.example.test/anthropic" if custom else "https://api.deepseek.com/anthropic",
            "timeout": 8.0, "max_retries": 0,
        }]
        assert closed == [True]


def model_reply(policy_refs, *, summary="", stop_reason="end_turn"):
    answer = json.dumps({"format": PROTOCOL, "summary": summary, "policy_refs": policy_refs}, ensure_ascii=False)
    return httpx.Response(200, json={
        "id": "msg_hospital_test", "type": "message", "role": "assistant", "model": "deepseek-flash",
        "content": [{"type": "text", "text": answer}], "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 24},
    })


def test_deepseek_chat_uses_sdk_for_grounded_guidance_and_local_booking(deepseek_browser):
    guide = get_guide("cancel")
    reference = next(iter(materials({"policy_evidence": [{**guide, "content": guide["text"]}]})["catalog"]))
    unused = get_guide("visit")
    demo, requests, _ = deepseek_browser(lambda: model_reply([reference]), lambda *_: [guide, unused])
    with demo:
        assert demo.get("/health").json() == {
            "simulation": True, "mode": "integrated", "chat_provider": "deepseek",
        }
        path = session(demo)
        slot, original = confirmed_on(demo, path, "2026-12-11")
        question = "我想了解怎么退号？备注：模拟私有内容TESTMARK。"
        guidance = demo.post(path + "/chat", json={"message": question})
        assert guidance.status_code == 200, guidance.text
        answer = guidance.json()
        assert answer["appointment"] == original
        assert answer["citations"] == [guide]
        assert guide["text"].split("。", 1)[0] in answer["message"]
        assert PROTOCOL not in answer["message"]
        assert answer["context"]["date"] == "2026-12-11"
        steps = {item["stage"]: item for item in answer["trace"]}
        assert steps["route"]["runtime"] == "echomind_agent_orchestrator"
        assert steps["retrieve"]["source_ids"] == [guide["id"], unused["id"]]
        assert steps["model"]["provider"] == "deepseek"
        assert steps["model"]["model"] == "deepseek-flash"
        assert steps["model"]["status"] == "ok"
        assert steps["model"]["stop_reason"] == "end_turn"
        assert steps["model"]["usage"]["output_tokens"] == 24

        request, = requests
        assert request["model"] == "deepseek-flash"
        assert request["thinking"] == {"type": "disabled"}
        assert "tools" not in request
        prompt = json.dumps(request["messages"], ensure_ascii=False)
        assert reference in prompt and "退号" in prompt
        assert "TESTMARK" not in prompt and question not in prompt
        assert original["id"] not in prompt and path.rsplit("/", 1)[1] not in prompt

        change = demo.post(path + "/chat", json={"message": "那改到明天"}).json()
        assert change["context"]["date"] == "2026-12-12"
        target = selected_on(demo, path, "2026-12-12")
        moved = demo.post(path + "/reschedule", json=reschedule_input(original, target)).json()["appointment"]
        assert moved["id"] == original["id"] and moved["slot"]["id"] != slot["id"]
        cancel = demo.post(path + "/cancel", json={"booking_id": moved["id"]}).json()
        assert cancel["appointment"]["status"] == "cancelled"
        assert len(requests) == 1


@pytest.mark.parametrize(("respond", "expected_status"), [
    (lambda: httpx.Response(503, json={"type": "error", "error": {
        "type": "api_error", "message": "private upstream failure details",
    }}), "unavailable"),
    (lambda: model_reply([]), "invalid_response"),
    (lambda: model_reply(["noncanonical-reference"]), "invalid_response"),
    (lambda: model_reply([], summary="private unsafe upstream prose"), "invalid_response"),
    (lambda: model_reply([], stop_reason="max_tokens"), "truncated"),
])
def test_deepseek_failure_uses_local_guidance_without_retry(deepseek_browser, respond, expected_status):
    demo, requests, guide = deepseek_browser(respond)
    with demo:
        path = session(demo)
        response = demo.post(path + "/chat", json={"message": "怎么退号？"})
        assert response.status_code == 200, response.text
        result = response.json()
        assert guide["text"].split("。", 1)[0] in result["message"]
        assert result["citations"] == [guide]
        assert result["appointment"] is None
        model = next(item for item in result["trace"] if item["stage"] == "model")
        assert model["status"] == expected_status
        assert len(requests) == model["model_calls"] == 1
        assert "private upstream" not in response.text and "private unsafe" not in response.text
        assert "noncanonical-reference" not in response.text


@pytest.mark.parametrize("guides", [["scope"], []])
def test_deepseek_is_not_called_for_scope_or_missing_guide(deepseek_browser, guides):
    def unexpected_call():
        pytest.fail("The model should not run without eligible guidance.")

    demo, requests, _ = deepseek_browser(unexpected_call, lambda *_: [get_guide(guide) for guide in guides])
    with demo:
        path = session(demo)
        question = "我该挂哪个科？" if guides else "怎么退号？"
        response = demo.post(path + "/chat", json={"message": question})
        assert response.status_code == 200, response.text
        assert [guide["id"] for guide in response.json()["citations"]] == guides
        assert not requests


def selected_on(client, path, visit_date):
    slot = next(slot for slot in search(client, path, date=visit_date)["slots"] if slot["time"] == "09:00")
    response = client.post(path + "/select", json={"slot_id": slot["id"]})
    assert response.status_code == 200, response.text
    return slot


def confirmed_on(client, path, visit_date):
    slot = selected_on(client, path, visit_date)
    response = client.post(path + "/confirm", json={"slot_id": slot["id"]})
    assert response.status_code == 200, response.text
    return slot, response.json()["appointment"]


def reschedule_input(appointment, slot):
    return {"booking_id": appointment["id"], "slot_id": slot["id"],
            "original_slot_id": appointment["slot"]["id"], "original_revision": appointment["revision"]}


def remaining_on(client, path, slot):
    return next(item["remaining"] for item in search(client, path, date=slot["date"])["slots"]
                if item["id"] == slot["id"])


def test_reschedule_atomically_switches_capacity_and_rejects_stale_retry(demo):
    path, observer = session(demo), session(demo)
    old, original = confirmed_on(demo, path, "2026-12-11")
    target = selected_on(demo, path, "2026-12-12")
    assert remaining_on(demo, observer, old) == 0
    assert remaining_on(demo, observer, target) == 1
    body = reschedule_input(original, target)
    advice = demo.post(path + "/chat", json={"message": "怎么改期？"}).json()
    assert advice["appointment"]["slot"]["id"] == old["id"]
    assert advice["citations"][0]["id"] == "reschedule"

    move_events = []
    for _ in range(2):
        response = demo.post(path + "/reschedule", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        current = result["appointment"]
        assert (current["id"], current["revision"], current["status"]) == (original["id"], 1, "confirmed")
        assert current["slot"]["id"] == target["id"]
        first, moved = current["history"]
        assert first == original["history"][0]
        assert moved["action"] == "reschedule"
        assert moved["from_slot"] == first["to_slot"]
        assert moved["to_slot"]["id"] == target["id"]
        move_events.append(moved)
        assert result["citations"][0]["id"] == "reschedule"
    assert move_events[0] == move_events[1]
    assert remaining_on(demo, observer, old) == 1
    assert remaining_on(demo, observer, target) == 0

    selected_on(demo, path, old["date"])
    moved_back = demo.post(path + "/reschedule", json=reschedule_input(current, old)).json()["appointment"]
    assert moved_back["revision"] == 2
    selected_on(demo, path, target["date"])
    assert demo.post(path + "/reschedule", json=body).status_code == 409
    saved = demo.get(path).json()["appointment"]
    assert saved["slot"]["id"] == old["id"]
    assert saved == moved_back
    assert remaining_on(demo, observer, old) == 0
    assert remaining_on(demo, observer, target) == 1


def test_lost_last_slot_preserves_original_appointment_and_capacity(demo):
    owner, competitor, observer = (session(demo) for _ in range(3))
    old, original = confirmed_on(demo, owner, "2026-12-11")
    target = selected_on(demo, owner, "2026-12-12")
    _, winner = confirmed_on(demo, competitor, target["date"])
    body = reschedule_input(original, target)
    denied = demo.post(owner + "/reschedule", json=body)
    assert denied.status_code == 409
    saved = demo.get(owner).json()["appointment"]
    assert saved == original
    assert remaining_on(demo, observer, old) == 0
    assert remaining_on(demo, observer, target) == 0
    assert demo.get(competitor).json()["appointment"] == winner
    assert demo.post(competitor + "/reschedule", json=body).status_code in (404, 409)
    assert demo.post(owner + "/reschedule", json={**body, "original_revision": False}).status_code == 422


def test_legacy_appointment_shows_only_observed_operations():
    service = HospitalBooking(today=date(2026, 12, 11))
    with TestClient(create_app(service)) as client:
        path = session(client)
        old, original = confirmed_on(client, path, "2026-12-11")
        session_id = path.rsplit("/", 1)[1]
        del service._sessions[session_id]["appointment"]["history"]
        assert client.get(path).json()["appointment"]["history"] == []

        target = selected_on(client, path, "2026-12-12")
        response = client.post(path + "/reschedule", json=reschedule_input(original, target))
        assert response.status_code == 200
        event, = response.json()["appointment"]["history"]
        assert (event["action"], event["from_slot"]["id"], event["to_slot"]["id"]) == (
            "reschedule", old["id"], target["id"],
        )

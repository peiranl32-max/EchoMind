import json
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agents.reply_sections import PROTOCOL
from api.hospital_demo import create_app
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking
from workflows.hospital_navigation import HospitalGuideUnavailable, MCPGuideResult, get_guide


def _client(runtime):
    return TestClient(create_app(HospitalBooking(today=date(2026, 12, 11)), agents=runtime))


def _chat(client, message):
    session = client.post("/sessions").json()["session_id"]
    response = client.post(f"/sessions/{session}/chat", json={"message": message})
    response.raise_for_status()
    return response.json()


@pytest.mark.parametrize("message", ["怎么取消预约？也告诉我怎么改期。", "怎么退号和改期？"])
@pytest.mark.parametrize("missing", [False, True])
def test_one_role_answers_each_requested_guide_and_marks_partial_evidence(message, missing):
    calls = []

    async def retrieve(question, intent, *, exact=False):
        calls.append((intent, exact))
        if intent == "reschedule" and missing:
            raise HospitalGuideUnavailable()
        return MCPGuideResult([get_guide(intent)], query_count=1, reranked=False)

    async def send(**request):
        if missing:
            pytest.fail("Incomplete evidence must not be passed to the provider")
        payload = json.loads(request["messages"][0]["content"])
        assert payload["required_source_ids"] == ["cancel", "reschedule"]
        # A partial model selection cannot discard the other verified guide.
        refs = [ref for ref, source in payload["reference_source_ids"].items() if source == "cancel"]
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[json.dumps({"format": PROTOCOL, "summary": "", "policy_refs": refs})],
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=send))
    with _client(HospitalAgents(retrieve, retrieval_backend="mcp-stdio", integrated=True, deepseek_client=client)) as api:
        reply = _chat(api, message)
    assert calls == [("cancel", True), ("reschedule", True)]
    assert reply["appointment"] is None
    assert [doc["id"] for doc in reply["citations"]] == (["cancel"] if missing else ["cancel", "reschedule"])
    assert "取消预约" in reply["message"]
    assert ("新时段确认成功后" in reply["message"]) is not missing
    assert reply["response_complete"] is not missing
    assert ("部分问题暂时没有" in reply["message"]) is missing
    assert len([step for step in reply["trace"] if step.get("model_calls") and step["stage"] == "model"]) == (0 if missing else 1)
    route = next(step for step in reply["trace"] if step["stage"] == "route")
    assert route["actual_agents"] == ["booking"]
    assert isinstance(reply["routing_confidence"], float) and reply["routing_reason"] == route["routing_reason"]
    assert reply["request_id"] == route["request_id"]
    assert reply["protocol_status"] == "structured_valid"
    assert reply["stop_reason"] == "end_turn"


@pytest.mark.parametrize("penalties, expected_role", [
    ({"navigation": 0.5, "availability": 0.0}, "availability"),
    ({"navigation": 0.5, "availability": 0.5}, "navigation"),
])
def test_routing_feedback_moves_only_unclassified_guidance(penalties, expected_role):
    async def retrieve(question, intent):
        return [get_guide("scope" if "什么科" in question else intent)]

    runtime = HospitalAgents(retrieve, integrated=True)
    with _client(runtime) as client:
        runtime.route_role_scores = lambda: penalties
        general = _chat(client, "请介绍一下")
        explicit = _chat(client, "怎么改期？")
        unsupported = _chat(client, "我应该挂什么科？")
    assert general["agent"] == expected_role
    assert [item["id"] for item in general["citations"]] == ["navigation"]
    assert general["routing_confidence"] == 1.0 - penalties[expected_role]
    assert ("可用角色" in general["routing_reason"]) == (expected_role == "availability")
    assert explicit["agent"] == "booking" and explicit["citations"][0]["id"] == "reschedule"
    assert unsupported["agent"] == "navigation" and unsupported["citations"][0]["id"] == "scope"


def test_role_model_override_and_truncation_status_are_reported():
    models = []

    async def send(**request):
        models.append(request["model"])
        if request["model"] == "guided-intent":
            return SimpleNamespace(stop_reason="end_turn", content=['{"intent":"reschedule","confidence":0.9}'])
        return SimpleNamespace(stop_reason="max_tokens", content=["{}"])

    async def retrieve(_, intent):
        return [get_guide(intent)]

    client = SimpleNamespace(messages=SimpleNamespace(create=send))
    runtime = HospitalAgents(retrieve, integrated=True, deepseek_client=client, deepseek_model="default-demo",
                             role_models={"intent": "guided-intent", "booking": "guided-booking"})
    with _client(runtime) as api:
        reply = _chat(api, "怎么取消预约？")
        _chat(api, "初诊要带什么？")
        _chat(api, "已经确认的预约换个时间怎么办？")
    assert models == ["guided-booking", "default-demo", "guided-intent", "guided-booking"]
    assert reply["stop_reason"] == "max_tokens" and reply["truncated"] is True and reply["fallback_used"] is True
    assert reply["protocol_status"] == "structured_valid"
    assert [stage["model"] for stage in reply["generation_details"] if stage["stage"] == "model"] == ["guided-booking"]

import asyncio
import json
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agents.reply_sections import PROTOCOL
from api.hospital_demo import create_app
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking
from workflows.hospital_navigation import HospitalGuideSearch, HospitalMCPGuideSearch


@pytest.mark.parametrize("model_order", [["visit"], ["PRIVATE-MARKER"]])
def test_mcp_model_rewrite_uses_only_approved_guides_and_keeps_request_budget(model_order):
    sent, tool_calls = [], []
    documents = HospitalGuideSearch.seed_documents()

    async def mcp(params):
        tool_calls.append(params["query"])
        return documents

    async def send(**request):
        payload = json.loads(request["messages"][0]["content"])
        sent.append((request["max_tokens"], payload))
        if "guide_candidates" in payload:
            output = {"guide_order": model_order}
        else:
            output = {"format": PROTOCOL, "summary": "", "policy_refs": list(payload["source_references"])}
        return SimpleNamespace(stop_reason="end_turn", content=[json.dumps(output, ensure_ascii=False)])

    search = HospitalMCPGuideSearch(SimpleNamespace(protocol_version="offline-fixture", search_handler=mcp))
    agents = HospitalAgents(search.retrieve_with_evidence, retrieval_backend="mcp-stdio", integrated=True,
                            deepseek_client=SimpleNamespace(messages=SimpleNamespace(create=send)))
    with TestClient(create_app(HospitalBooking(today=date(2026, 12, 11)), agents=agents)) as client:
        session_id = client.post("/sessions").json()["session_id"]
        response = client.post(f"/sessions/{session_id}/chat", json={
            "message": "第一次过去，报到要带什么？备注 PRIVATE-MARKER 13900001111",
        })
        assert response.status_code == 200
    reply = response.json()
    assert reply["appointment"] is None
    assert [doc["id"] for doc in reply["citations"]] == ["visit"]
    assert "PRIVATE-MARKER" not in reply["message"]
    assert len(tool_calls) == 2 and tool_calls[0] == "报到" and tool_calls[1].startswith("初诊与演示须知\n")
    assert not any(private in str(sent) or private in str(tool_calls) for private in ("PRIVATE-MARKER", "13900001111"))
    retrieve = next(item for item in reply["trace"] if item["stage"] == "retrieve")
    models = [item for item in reply["trace"] if item["stage"] == "model"]
    assert retrieve["reranked"] and retrieve["query_count"] == 2
    assert all(item["agent"] == "navigation" and item["backend"] == "langchain" for item in models)
    if model_order == ["visit"]:
        assert retrieve["model_reranked"]
        assert [limit for limit, _ in sent] == [80, 256]
        assert [item["purpose"] for item in models] == ["retrieve", "answer"]
        assert all(item["status"] == "ok" for item in models)
    else:
        assert not retrieve["model_reranked"]
        assert reply["fallback_used"]
        assert len(sent) == 1 and models[0]["status"] == "invalid_response"


def test_model_monitor_skips_refinement_for_selected_role_only():
    async def unexpected_call(**_):
        pytest.fail("Throttled role cannot make a provider request")

    agents = HospitalAgents(integrated=True,
                            deepseek_client=SimpleNamespace(messages=SimpleNamespace(create=unexpected_call)))
    checked = []
    agents.role_model_allowed = lambda role: checked.append(role) or False
    reply = asyncio.run(agents.run("cancel", question="怎么退号？"))
    model = next(item for item in reply["trace"] if item["stage"] == "model")
    assert checked == ["booking"]
    assert model["status"] == "monitor_fallback" and model["model_calls"] == 0
    assert [doc["id"] for doc in reply["citations"]] == ["cancel"]


def test_unanchored_guide_uses_answer_budget_after_intent_vote(monkeypatch):
    monkeypatch.setattr("workflows.hospital_language._embedding_vote",
                        lambda _: [("navigation", 0.51), ("visit", 0.50)])
    documents = HospitalGuideSearch.seed_documents()
    sent = []

    async def search(_):
        return documents

    async def send(**request):
        payload = json.loads(request["messages"][0]["content"])
        sent.append(payload)
        output = ({"intent": "navigation", "confidence": 0.8} if "candidates" in payload else
                  {"format": PROTOCOL, "summary": "", "policy_refs": list(payload["source_references"])})
        return SimpleNamespace(stop_reason="end_turn", content=[json.dumps(output, ensure_ascii=False)])

    guides = HospitalMCPGuideSearch(SimpleNamespace(protocol_version="offline-fixture", search_handler=search))
    agents = HospitalAgents(guides.retrieve_with_evidence, retrieval_backend="mcp-stdio", integrated=True,
                            deepseek_client=SimpleNamespace(messages=SimpleNamespace(create=send)))
    with TestClient(create_app(HospitalBooking(today=date(2026, 12, 11)), agents=agents)) as client:
        session_id = client.post("/sessions").json()["session_id"]
        response = client.post(f"/sessions/{session_id}/chat", json={"message": "证件和科室需要什么？"})
        assert response.status_code == 200

    reply = response.json()
    assert reply["appointment"] is None
    assert [item["purpose"] for item in reply["trace"] if item.get("model_calls")] == ["intent", "answer"]
    assert len(sent) == 2 and not any("guide_candidates" in payload for payload in sent)

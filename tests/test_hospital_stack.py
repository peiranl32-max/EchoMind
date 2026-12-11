import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.reply_sections import PROTOCOL, materials
from core.skill_loader import SkillManager
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_navigation import get_guide, retrieve_guidance


def skills_from(root):
    manager = SkillManager(root)
    manager.load()
    return manager


def test_graph_runs_langchain_roles_with_independent_guides_and_skills():
    async def run():
        both_roles = asyncio.Event()
        calls = []

        async def retrieve(question, intent):
            calls.append((question, intent))
            if len(calls) == 2:
                both_roles.set()
            await asyncio.wait_for(both_roles.wait(), timeout=2)
            return [get_guide(intent)]

        manager = skills_from(Path(__file__).resolve().parents[1] / "skills" / "hospital")
        agents = HospitalAgents(retrieve, integrated=True, skill_manager=manager)
        reply = await agents.run("availability", question="查明天的号源，顺便告诉我怎么退号",
                                 message="有两个模拟时段", supporting_intents=("cancel",))
        return reply, calls

    reply, calls = asyncio.run(run())
    assert {intent for _, intent in calls} == {"availability", "cancel"}
    assert len(calls) == 2
    assert "有两个模拟时段" in reply["message"]
    assert {doc["id"] for doc in reply["citations"]} == {"availability", "cancel"}
    route = next(step for step in reply["trace"] if step["stage"] == "route")
    assert route["orchestration_backend"] == "langgraph"
    assert route["execution_backend"] == "langchain"
    assert route["skills"] == ["hospital_availability", "hospital_booking"]
    assert route["model_calls"] == 0
    assert [step["response_complete"] for step in reply["trace"] if step["stage"] == "composer"] == [True]


@pytest.mark.parametrize(("stop", "status"), [
    ("end_turn", "ok"), ("max_tokens", "truncated"),
    ("end_turn", "invalid_response"), (None, "unavailable"),
])
def test_langchain_deepseek_preserves_budget_stop_and_reload(tmp_path, stop, status):
    skill_file = tmp_path / "SKILL.md"
    template = "---\nname: role_skill\nagents: hospital_booking\n---\n{}\n"
    skill_file.write_text(template.format("FIRST_RULE"), encoding="utf-8")
    manager = skills_from(tmp_path)
    sent = []

    async def send(**request):
        sent.append(request)
        if status == "unavailable":
            raise TimeoutError("private upstream detail")
        guide = get_guide("cancel")
        catalog = materials({"policy_evidence": [{**guide, "content": guide["text"]}]})["catalog"]
        refs = ["ref_does_not_exist"] if status == "invalid_response" else list(catalog)
        payload = {"format": PROTOCOL, "summary": "", "policy_refs": refs}
        return SimpleNamespace(stop_reason=stop, usage=SimpleNamespace(input_tokens=41, output_tokens=11),
                               content=[{"type": "text", "text": json.dumps(payload)}])

    client = SimpleNamespace(messages=SimpleNamespace(create=send))
    agents = HospitalAgents(retrieve_guidance, integrated=True, skill_manager=manager, deepseek_client=client)
    first = asyncio.run(agents.run("cancel", question="怎么退号？ PRIVATE_MARKER"))
    skill_file.write_text(template.format("UPDATED_RULE"), encoding="utf-8")
    manager.reload()
    second = asyncio.run(agents.run("cancel", question="怎么退号？ PRIVATE_MARKER"))
    assert len(sent) == 2
    assert "FIRST_RULE" in sent[0]["system"] and "FIRST_RULE" not in sent[1]["system"]
    assert "UPDATED_RULE" in sent[1]["system"]
    assert all("PRIVATE_MARKER" not in json.dumps(request) for request in sent)
    assert all(request["max_tokens"] == 256 and "tools" not in request for request in sent)
    assert all(request["extra_body"] == {"thinking": {"type": "disabled"}} for request in sent)
    assert all("退号" in request["messages"][0]["content"] for request in sent)
    for reply in (first, second):
        model = next(step for step in reply["trace"] if step["stage"] == "model")
        assert model["backend"] == "langchain"
        assert model["stop_reason"] == stop
        assert model["status"] == status
        assert model["model_calls"] == 1
        if status == "unavailable":
            assert "usage" not in model
            assert model["error_type"] == "TimeoutError"
        else:
            assert model["usage"] == {"input_tokens": 41, "output_tokens": 11}
        assert [doc["id"] for doc in reply["citations"]] == ["cancel"]
        assert "private upstream detail" not in json.dumps(reply)
        assert "ref_does_not_exist" not in json.dumps(reply)
        assert PROTOCOL not in reply["message"]

    agents.model_available = lambda: False
    guarded = asyncio.run(agents.run("cancel", question="怎么退号？"))
    model = next(step for step in guarded["trace"] if step["stage"] == "model")
    assert model["status"] == "monitor_fallback" and model["model_calls"] == 0
    assert len(sent) == 2
    assert [doc["id"] for doc in guarded["citations"]] == ["cancel"]

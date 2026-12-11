import asyncio
import json
from types import SimpleNamespace

from agents.reply_sections import PROTOCOL
from workflows.hospital_agents import HospitalAgents, _GuideTransport
from workflows.hospital_booking import HospitalBooking
from workflows.hospital_navigation import get_guide


def test_agent_uses_related_history_and_validated_profile_without_treating_them_as_current_facts():
    sent = []

    async def create(**request):
        payload = json.loads(request["messages"][0]["content"])
        sent.append(payload)
        if "candidates" in payload:
            output = {"intent": "reschedule"}
        else:
            output = {"format": PROTOCOL, "summary": "", "policy_refs": list(payload["source_references"])}
        return SimpleNamespace(stop_reason="end_turn", content=[json.dumps(output)])

    async def exercise():
        runtime = HospitalAgents(lambda query, intent: [get_guide(intent)],
                                 deepseek_client=SimpleNamespace(messages=SimpleNamespace(create=create)),
                                 integrated=True)
        question = "预约已经确认了，怎么换个预约时段？ PRIVATE_UTTERANCE"
        current = {"campus": "east", "department": "eye", "date": "2026-12-11", "key": "PRIVATE_KEY"}
        history = {
            "summaries": [
                {"intent": "cancel", "context": {"campus": "west"}, "actions": ["cancel_booking"]},
                {"intent": "reschedule", "context": {"campus": "west", "date": "2026-12-03"},
                 "actions": ["discuss_guide"], "content": "PRIVATE_DIALOGUE"},
            ],
            "profile": {"active": True, "generated": {
                "campus": {"value": "west", "observations": 3},
                "department": {"value": "dental", "observations": True},
                "intent": {"value": "reschedule", "observations": 2},
                "notes": {"value": "PRIVATE_PROFILE", "observations": 4},
            }},
        }
        plan = await runtime.interpret(question, current, history=history, catalog=HospitalBooking().catalog())
        assert plan.intent == "reschedule" and plan.patch == {} and not plan.lookup
        result = await runtime.run(plan.intent, question=question, context=current, administrative_memory=history,
                                   history=[{"role": "assistant", "content": "visit。 PRIVATE_WORKING_MEMORY"}])
        assert result["trace"][0]["memory_summary_count"] == 1
        assert result["trace"][0]["memory_profile_fields"] == ["campus", "intent"]
        assert [source["id"] for source in result["citations"]] == ["reschedule"]
        assert "西院区" not in result["message"] and current["campus"] == "east"

    asyncio.run(exercise())
    assert len(sent) == 2
    assert sent[0]["administrative_memory"] == {
        "related_summaries": [{"intent": "reschedule", "source": "dialogue", "campus": "西院区"}],
    }
    assert sent[1]["context"] == {"campus": "东院区", "department": "眼科"}
    assert sent[1]["recent_topics"] == ["visit"]
    assert sent[1]["administrative_memory"] == {
        **sent[0]["administrative_memory"],
        "observed_preferences": {
            "campus": {"value": "西院区", "observations": 3},
            "intent": {"value": "reschedule", "observations": 2},
        },
    }
    assert all(value not in json.dumps(sent) for value in ("PRIVATE_", "2026-12-03", "2026-12-11"))


def test_inactive_or_unrelated_profile_is_omitted_and_trusted_operations_stay_local():
    sent = []

    async def create(**request):
        payload = json.loads(request["messages"][0]["content"])
        sent.append(payload)
        output = {"format": PROTOCOL, "summary": "", "policy_refs": list(payload["source_references"])}
        return SimpleNamespace(stop_reason="end_turn", content=[json.dumps(output)])

    async def exercise():
        runtime = HospitalAgents(deepseek_client=SimpleNamespace(messages=SimpleNamespace(create=create)))
        history = {"profile": {"active": True, "generated": {"campus": {"value": "west", "observations": 2}}}}
        await runtime.run("cancel", question="怎么退号？", administrative_memory=history)
        inactive = {"profile": {**history["profile"], "active": False}}
        await runtime.run("reschedule", question="怎么改期？", administrative_memory=inactive)
        await runtime.run("availability", question="查一下号源", message="已有号源，等你选择。", administrative_memory=history)
        outside = await runtime.run("navigation", question="发烧应该挂什么科？", administrative_memory=history)
        assert "memory_profile_fields" not in outside["trace"][0]

    asyncio.run(exercise())
    assert len(sent) == 2
    assert all("administrative_memory" not in payload for payload in sent)


def test_parallel_roles_receive_only_their_own_history(monkeypatch):
    packets = {}
    actual_create = _GuideTransport.create

    async def capture(self, **request):
        for message in request["messages"]:
            content = message["content"]
            if isinstance(content, str) and content.startswith("[角色输入契约]\n"):
                packet = json.loads(content.removeprefix("[角色输入契约]\n"))
                packets[packet["intent"]] = packet
        return await actual_create(self, **request)

    monkeypatch.setattr(_GuideTransport, "create", capture)
    holder = {"summaries": [
        {"intent": "cancel", "context": {"date": "2026-12-01"}, "actions": ["discuss_guide"]},
        {"intent": "availability", "context": {"campus": "west"}, "actions": ["search_slots"]},
    ], "profile": {"active": True, "generated": {"campus": {"value": "west", "observations": 2}}}}
    reply = asyncio.run(HospitalAgents(integrated=True).run(
        "cancel", question="怎么退号？另外没号时能在哪查余量？", supporting_intents=("availability",),
        administrative_memory=holder,
    ))
    assert {source["id"] for source in reply["citations"]} == {"cancel", "availability"}
    assert packets["cancel"]["administrative_memory"] == {"related_summaries": [{"intent": "cancel", "source": "dialogue"}]}
    assert packets["availability"]["administrative_memory"] == {
        "related_summaries": [{"intent": "availability", "source": "operation", "campus": "西院区"}],
        "observed_preferences": {"campus": {"value": "西院区", "observations": 2}},
    }

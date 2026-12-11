import asyncio
import json
from datetime import date
from types import SimpleNamespace

from agents.reply_sections import PROTOCOL
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking


def test_parallel_roles_compose_only_verified_policy_without_repetition():
    async def run():
        agents = HospitalAgents()
        question = "怎么退号？另外没号时能在哪查余量？"
        plan = await agents.interpret(question, {}, catalog=HospitalBooking(today=date(2026, 12, 11)).catalog())
        answer = await agents.run(plan.intent, question=question, supporting_intents=plan.supporting_intents)

        route = next(step for step in answer["trace"] if step["stage"] == "route")
        composer = next(step for step in answer["trace"] if step["stage"] == "composer")
        assert route["primary_agent"] == "booking"
        assert route["supporting_agents"] == ["availability"]
        assert route["actual_agents"] == ["booking", "availability"]
        assert composer["status"] == "ok" and composer["response_complete"]
        assert {item["id"] for item in answer["citations"]} == {"cancel", "availability"}
        assert answer["message"].count("点击取消预约") == 1
        assert answer["message"].count("确认时会再次核验") == 1

    asyncio.run(run())


def test_deepseek_intent_and_grounded_answer_receive_public_projection_only():
    requests = []
    question = "预约已经确认了，怎么换个预约时段？备注 TESTMARK 13900001111"

    async def reply(**request):
        payload = json.loads(request["messages"][0]["content"])
        requests.append(payload)
        if len(requests) == 1:
            output = {"intent": "reschedule", "confidence": 0.9}
        else:
            allowed = payload["allowed_openings"]
            output = {"format": PROTOCOL, "summary": allowed[0], "policy_refs": list(payload["source_references"])}
        return SimpleNamespace(stop_reason="end_turn", content=[json.dumps(output, ensure_ascii=False)])

    async def run():
        client = SimpleNamespace(messages=SimpleNamespace(create=reply))
        agents = HospitalAgents(deepseek_client=client)
        context = {"campus": "west", "department": "dental", "date": "2026-12-11"}
        history = {"summaries": [{"intent": "availability", "context": context}]}
        plan = await agents.interpret(question, context, history=history, catalog=HospitalBooking().catalog())
        assert plan.intent == "reschedule" and not plan.lookup and plan.patch == {}
        assert plan.trace["provider"] == "deepseek" and plan.trace["status"] == "ok"
        assert plan.trace["model_vote"] == "reschedule"
        assert plan.trace["fusion_scores"]["reschedule"] > plan.trace["fusion_scores"]["booking"]
        answer = await agents.run(plan.intent, question=question, context=context)
        model = next(item for item in answer["trace"] if item["stage"] == "model")
        assert model["status"] == "ok"
        assert answer["message"].startswith("如果要改期")
        assert answer["citations"][0]["id"] == "reschedule"

    asyncio.run(run())
    assert len(requests) == 2 and requests[0]["recent_topics"] == ["availability"]
    assert requests[0]["candidates"] == ["reschedule", "booking"]
    assert requests[1]["context"] == {"campus": "西院区", "department": "口腔科"}
    assert all(value not in str(requests) for value in ("TESTMARK", "13900001111", "2026-12-11"))


def test_weak_model_vote_does_not_override_rule_and_vector_scores():
    async def send(**_):
        return SimpleNamespace(stop_reason="end_turn", content=['{"intent":"booking","confidence":0.01}'])

    agents = HospitalAgents(deepseek_client=SimpleNamespace(messages=SimpleNamespace(create=send)))
    plan = asyncio.run(agents.interpret("预约已经确认了，怎么换个预约时段？", {},
                                        catalog=HospitalBooking().catalog()))
    assert plan.intent == "reschedule" and not plan.lookup
    assert plan.trace["model_vote"] == "booking"
    assert plan.trace["signal_weights"] == {"model": 0.7, "embedding": 0.2, "rule": 0.1}

import asyncio
from datetime import date
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from memory.hospital_memory import HospitalMemory
from memory.hospital_profile_background import HospitalProfileBackground
from test_hospital_profile_background import BackgroundRedis
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking


def test_background_profile_context_crosses_authorized_sessions_without_changing_booking():
    model_inputs = []

    async def generate(history):
        model_inputs.append(history)
        return SimpleNamespace(content=[{"type": "text", "text": '{"department":"dental"}'}],
                               stop_reason="end_turn", usage={"output_tokens": 9})

    booking = HospitalBooking(today=date(2026, 12, 11))
    memory = HospitalMemory(BackgroundRedis(), profile_generator=generate)
    worker = HospitalProfileBackground(memory, debounce=0)
    app = create_app(booking, agents=HospitalAgents(integrated=True), long_memory=memory,
                     profile_background=worker)

    with TestClient(app) as client:
        previous = "/sessions/" + client.post("/sessions").json()["session_id"]
        upcoming = "/sessions/" + client.post("/sessions").json()["session_id"]
        private = "/sessions/" + client.post("/sessions").json()["session_id"]
        headers = {"X-EchoMind-Memory-Key": client.post("/memory/accounts").json()["key"]}
        for utterance in ("我一般会选西院区口腔科，初诊报到要带什么？", "我更喜欢西院区牙科，初诊要带什么？"):
            reply = client.post(previous + "/chat", headers=headers, json={"message": utterance})
            assert reply.status_code == 200
            assert reply.json()["appointment"] is None

        async def wait_for_profile():
            for _ in range(100):
                stored = await memory.read("unrelated-session", profile_key=next(iter(headers.values())))
                if stored["profile"].get("generated"):
                    return
                await asyncio.sleep(0.03)
            raise AssertionError("Background profile was not generated")

        client.portal.call(wait_for_profile)
        assert len(model_inputs) == 1
        assert model_inputs[0]["department"] == {"dental": 2}

        question = {"message": "初诊报到要带什么？"}
        for path, auth, expected_fields in ((upcoming, headers, ["department"]), (private, {}, [])):
            before = client.get(path).json()
            reply = client.post(path + "/chat", headers=auth, json=question)
            assert reply.status_code == 200
            result = reply.json()
            route = next(item for item in result["trace"] if item["stage"] == "route")
            assert route.get("memory_profile_fields", []) == expected_fields
            assert result["context"] == before["context"] and result["appointment"] is None
            assert not any(item.get("model_calls") for item in result["trace"])

        monitor = client.get("/monitor").json()["counts"]
        assert monitor["model_calls"] == monitor["background_profile_model_calls"] == 1

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from workflows import hospital_booking
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking


@pytest.fixture
def demo():
    async def fail_if_called(**_):
        pytest.fail("lookup and booking instructions must not need a model call")

    agents = HospitalAgents(deepseek_client=SimpleNamespace(messages=SimpleNamespace(create=fail_if_called)))
    booking = HospitalBooking(today=date(2026, 12, 11))
    with TestClient(create_app(booking, agents=agents)) as client:
        yield client


def prepare(client, campus="east", department="general"):
    path = "/sessions/" + client.post("/sessions").json()["session_id"]
    response = client.post(path + "/search", json={"campus": campus, "department": department, "date": "2026-12-11"})
    assert response.status_code == 200
    return path, response.json()


def chat(client, path, message):
    response = client.post(path + "/chat", json={"message": message})
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize("question", ["明天下午还有号吗？", "查一下明天午后的号源"])
def test_named_period_filters_counts_and_cross_campus_alternatives(demo, question):
    path, whole_day = prepare(demo)
    assert any(s["remaining"] > 0 and s["time"] < "12:00" for s in whole_day["slots"])
    reply = chat(demo, path, question)
    assert reply["requested_daypart"] == "afternoon"
    assert reply["context"] == {"campus": "east", "department": "general", "date": "2026-12-12"}
    assert [(s["time"], s["remaining"]) for s in reply["slots"]] == [("14:00", 0)]
    assert [(s["campus"], s["time"], s["remaining"]) for s in reply["alternative_slots"]] == [("west", "14:00", 1)]
    assert "下午没有可选时段" in reply["message"]
    assert reply["appointment"] is None

    destination = demo.post(path + "/search", json={**reply["context"], "campus": "west", "daypart": "afternoon"}).json()
    assert [s["time"] for s in destination["slots"]] == ["14:00"]


def test_clarification_survives_read_and_is_consumed_in_one_session(demo):
    path, _ = prepare(demo, campus="west", department="dental")
    other, _ = prepare(demo, campus="west", department="dental")
    pending = chat(demo, path, "能不能晚一点？")
    assert pending["time_clarification_pending"] and pending["slots"] == []
    assert demo.get(path).json()["time_clarification_pending"] is True
    assert chat(demo, other, "下午就行")["slots"] == []

    reply = chat(demo, path, "下午就行")
    assert reply["requested_daypart"] == "afternoon"
    assert [(s["time"], s["remaining"]) for s in reply["slots"]] == [("14:00", 2)]
    assert reply["time_clarification_pending"] is False
    assert reply["context"]["date"] == "2026-12-11"
    assert chat(demo, path, "下午就行")["slots"] == []


def test_mixed_lookup_and_cancel_guidance_keep_confirmed_booking(demo):
    path, original = prepare(demo)
    slot = next(row for row in original["slots"] if row["remaining"] > 0)
    payload = {"slot_id": slot["id"]}
    assert demo.post(path + "/select", json=payload).status_code == 200
    confirmed = demo.post(path + "/confirm", json=payload).json()["appointment"]

    reply = chat(demo, path, "查一下明天的号源，顺便告诉我怎么取消预约")
    assert reply["appointment"] == confirmed
    assert reply["context"]["date"] == "2026-12-12"
    assert all(row["date"] == "2026-12-12" for row in reply["slots"])
    assert "找到 2 个可选时段" in reply["message"]
    assert "点击取消预约" in reply["message"]
    assert {"availability", "cancel"} <= {doc["id"] for doc in reply["citations"]}
    composer = next(step for step in reply["trace"] if step["stage"] == "composer")
    assert composer["response_complete"]

    negated = chat(demo, path, "查后天的号源，请先别取消预约")
    assert negated["context"]["date"] == "2026-12-13"
    assert negated["appointment"] == confirmed
    assert "点击取消预约" not in negated["message"]
    clarified = chat(demo, path, "查明天的号源，不要东院")
    assert clarified["context"] == negated["context"]
    assert clarified["slots"] == []


def test_clinical_request_does_not_apply_new_search_conditions(demo):
    path, original = prepare(demo)
    reply = chat(demo, path, "我应该挂什么科？顺便查明天下午的号源")
    assert reply["context"] == original["context"]
    assert reply["slots"] == [] and reply["appointment"] is None
    assert [doc["id"] for doc in reply["citations"]] == ["scope"]


def test_existing_session_shape_and_shenzhen_local_date(monkeypatch):
    instant = datetime(2026, 12, 10, 17, tzinfo=timezone.utc)

    class Clock:
        @staticmethod
        def now(tz):
            return instant.astimezone(tz)

    monkeypatch.setattr(hospital_booking, "datetime", Clock)
    booking = HospitalBooking()
    assert booking.catalog()["today"] == "2026-12-11"

    record = {"context": {"campus": "east", "department": "general", "date": "2026-12-11"},
              "selected_slot": None, "appointment": None}
    assert not booking._snapshot("sample", booking._load_session(json.dumps(record), False), {})[
        "time_clarification_pending"
    ]

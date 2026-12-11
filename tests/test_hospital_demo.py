from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from workflows.hospital_booking import HospitalBooking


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
    from workflows.hospital_agents import HospitalAgents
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

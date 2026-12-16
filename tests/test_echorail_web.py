"""Exercise the actual button route with an isolated simulator and local journal."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from api.rail_booking import RailBooking
from echorail.applications import prepare_reschedule
from echorail.journal import digest
from echorail.runtime import Runtime
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import BookingUnavailable, HospitalBooking


@pytest.fixture
def booking():
    return HospitalBooking(today=date(2026, 12, 11))


def _post(client, facts):
    body = dict(facts)
    return client.post(f"/sessions/{body.pop('session_id')}/reschedule", json=body)


def test_explicit_button_only_and_legacy_opt_out(tmp_path, booking):
    facts = prepare_reschedule(booking)
    path = "/sessions/" + facts["session_id"]
    with TestClient(create_app(booking, rail_directory=tmp_path)) as client:
        assert client.get("/health").json()["harness"] == "echorail"
        advice = client.post(path + "/chat", json={"message": "确认改期"}).json()
        assert advice["appointment"]["revision"] == 0 and "harness" not in advice
        assert _post(client, {**facts, "original_revision": False}).status_code == 422
        assert _post(client, {**facts, "booking_id": "wrong"}).status_code == 404
    with TestClient(create_app(booking)) as legacy:
        assert "harness" not in legacy.get("/health").json()
        assert "harness" not in _post(legacy, facts).json()
    # An old response was lost before EchoRail was enabled. Recheck the
    # transition from the original inventory, without executing the write again.
    with TestClient(create_app(booking, rail_directory=tmp_path)) as client:
        replay = _post(client, facts)
        assert replay.status_code == 200 and replay.json()["harness"]["tool_calls"] == 0


def test_button_approval_replay_and_stale_after_another_move(tmp_path, booking):
    facts = prepare_reschedule(booking)
    with TestClient(create_app(booking, rail_directory=tmp_path)) as client:
        first = _post(client, facts)
        assert first.status_code == 200
        report = first.json()
        assert report["harness"] == {
            "status": "completed", "steps": 3, "tool_calls": 2, "checks": 0, "replayed": False,
        }
        assert {"stage": "harness", **report["harness"]} in report["trace"]
        path = f"/sessions/{facts['session_id']}/trace/tool/{report['request_id']}"
        saved = client.get(path).json()["trace"]
        assert {"stage": "harness", **report["harness"]} in saved
        assert {"stage": "tool", "name": "reschedule_booking"} in report["trace"]
        assert report["citations"][0]["id"] == "reschedule"
        public = json.dumps(report["trace"])
        for private in (facts["session_id"], facts["booking_id"], "sqlite", "approval"):
            assert private not in public
        assert facts["session_id"].encode() not in (tmp_path / "rail-booking.sqlite3").read_bytes()

    with TestClient(create_app(booking, rail_directory=tmp_path)) as reopened:
        second = _post(reopened, facts)
        assert second.status_code == 200 and second.json()["harness"]["replayed"]
        assert second.json()["appointment"] == report["appointment"]
        assert not any(item["stage"] == "tool" for item in second.json()["trace"])
        booking.select(facts["session_id"], facts["original_slot_id"])
        back = _post(reopened, {
            **facts, "original_revision": 1, "slot_id": facts["original_slot_id"],
            "original_slot_id": facts["slot_id"],
        })
        assert back.status_code == 200 and back.json()["appointment"]["revision"] == 2
        booking.select(facts["session_id"], facts["slot_id"])
        stale = _post(reopened, facts)
        assert stale.status_code == 409 and "原预约仍有效" not in stale.json()["detail"]


def test_integrated_agent_still_renders_verified_guidance(tmp_path, booking):
    facts = prepare_reschedule(booking)
    agents = HospitalAgents(integrated=True)
    with TestClient(create_app(booking, agents=agents, rail_directory=tmp_path)) as client:
        response = _post(client, facts)
        assert response.status_code == 200
        result = response.json()
        stages = {step["stage"]: step for step in result["trace"]}
        assert stages["route"]["execution_backend"] == "langchain"
        assert stages["route"]["orchestration_backend"] == "langgraph"
        assert stages["harness"]["status"] == "completed"
        assert stages["protocol"]["status"] == "structured_valid"
        assert result["citations"][0]["id"] == "reschedule"
        assert result["appointment"]["revision"] == 1


def test_button_cannot_approve_a_substituted_target(tmp_path, booking, monkeypatch):
    facts = prepare_reschedule(booking)
    rail = RailBooking(booking, tmp_path)
    start = Runtime.start

    def substituted(*args):
        pending = start(*args)
        pending["approval"]["arguments"]["slot_id"] = "different"
        return pending

    monkeypatch.setattr(Runtime, "start", substituted)
    with pytest.raises(BookingUnavailable, match="确认信息不一致"):
        rail.reschedule(facts)
    assert booking.state(facts["session_id"])["appointment"]["revision"] == 0


def test_race_then_fresh_confirmation_after_seat_released(tmp_path, booking):
    requests = [prepare_reschedule(booking) for _ in range(2)]
    with TestClient(create_app(booking, rail_directory=tmp_path)) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(lambda facts: _post(client, facts), requests))
        assert sorted(r.status_code for r in replies) == [200, 409]
        winner, loser = sorted(range(2), key=lambda i: replies[i].status_code)
        assert "原预约仍有效" in replies[loser].json()["detail"]
        kept = booking.state(requests[loser]["session_id"])["appointment"]
        assert kept["slot"]["id"] == requests[loser]["original_slot_id"] and kept["revision"] == 0
        assert _post(client, requests[loser]).status_code == 409
        booking.cancel(requests[winner]["session_id"], requests[winner]["booking_id"])
        stale = _post(client, requests[winner])
        assert stale.status_code == 409 and "原预约仍有效" not in stale.json()["detail"]
        retry = _post(client, requests[loser])
        assert retry.status_code == 200 and retry.json()["appointment"]["revision"] == 1


def test_uncertain_write_is_not_dispatched_again_or_claimed_success(tmp_path, booking, monkeypatch):
    facts = prepare_reschedule(booking)
    attempts = []

    def uncertain(**args):
        attempts.append(args)
        raise RuntimeError("unknown write outcome")

    monkeypatch.setattr(booking, "reschedule", uncertain)
    for _ in range(2):
        with TestClient(create_app(booking, rail_directory=tmp_path)) as client:
            response = _post(client, facts)
            assert response.status_code == 503
            assert "原预约仍有效" not in response.text and "unknown write outcome" not in response.text
    assert attempts == [facts]


def test_duplicate_button_busy_and_recover_lost_ack(tmp_path, booking, monkeypatch):
    facts = prepare_reschedule(booking)
    rail = RailBooking(booking, tmp_path)
    with TestClient(create_app(booking, rail_directory=tmp_path)) as client:
        with rail.store.guard("web-" + digest(facts["session_id"])):
            assert _post(client, facts).status_code == 409
    assert booking.state(facts["session_id"])["appointment"]["revision"] == 0

    def interrupt(name, _result):
        if name == "reschedule_booking":
            raise InterruptedError("after commit")

    with monkeypatch.context() as fault:
        fault.setattr("api.rail_booking.Runtime", lambda *args: Runtime(*args, after_call=interrupt))
        with pytest.raises(BookingUnavailable, match="改期记录"):
            rail.reschedule(facts)
    monkeypatch.setattr(booking, "reschedule", lambda **_: pytest.fail("duplicate dispatch"))
    with TestClient(create_app(booking, rail_directory=tmp_path)) as client:
        report = _post(client, facts)
        assert report.status_code == 200
        assert report.json()["harness"]["checks"] == 1 and report.json()["harness"]["replayed"]
        assert report.json()["appointment"]["revision"] == 1

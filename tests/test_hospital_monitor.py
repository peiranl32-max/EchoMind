import asyncio
from datetime import date

import httpx
from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from monitor.hospital_monitor import HospitalMonitor
from workflows.hospital_booking import HospitalBooking


def test_model_routing_cooldown_and_http_alerts():
    seconds = 10
    monitor = HospitalMonitor(clock=lambda: seconds)
    failure = {"stage": "model", "status": "timeout", "model_calls": 1}
    success = {"stage": "model", "status": "ok", "model_calls": 1}
    monitor.record([failure, success], 5)
    for _ in range(2):
        monitor.record([failure], 5)
        assert monitor.model_available()
    monitor.record([failure], 5)
    assert not monitor.model_available()
    monitor.record([{"stage": "model", "status": "monitor_fallback", "model_calls": 0}], 3)
    for code in (200, 200, 409, 200, 503):
        monitor.record_request("POST", "/sessions/{session_id}/confirm", code, 3500)

    stats = monitor.snapshot()
    assert stats["counts"]["monitor_fallback"] == 1
    assert stats["counts"]["model_calls"] == 5
    assert stats["http"]["recent_5xx"] == 1
    assert stats["alerts"] == ["high_http_5xx_rate", "high_request_latency", "model_cooldown"]
    seconds += 30
    assert monitor.model_available()


def test_http_middleware_records_failed_operation_without_session_id():
    with TestClient(create_app(HospitalBooking(today=date(2026, 12, 11)))) as client:
        session = client.post("/sessions").json()["session_id"]
        reply = client.post(f"/sessions/{session}/confirm", json={"slot_id": "unselected"})
        assert reply.status_code == 409
        assert client.get("/monitor").json()["http"]["status_counts"] == {"201": 1, "409": 1}
        metrics = client.get("/metrics").text
        assert 'code="409",method="POST",route="/sessions/{session_id}/confirm"' in metrics
        assert session not in metrics


def test_slow_role_switches_to_local_while_other_roles_remain_available():
    seconds = 5
    monitor = HospitalMonitor(clock=lambda: seconds)
    for _ in range(5):
        monitor.record([{"stage": "model", "status": "unavailable", "model_calls": 1,
                         "agent": "booking", "duration_ms": 8500},
                        {"stage": "model", "status": "ok", "model_calls": 1,
                         "agent": "navigation", "duration_ms": 200}], 10)
    assert monitor.model_available()
    assert not monitor.role_model_allowed("booking")
    assert monitor.role_model_allowed("navigation")
    assert monitor.snapshot()["local_roles"] == ["booking"]
    seconds += 30
    assert monitor.role_model_allowed("booking")


def test_webhook_sends_only_new_alert_codes_without_request_details():
    posted = []

    async def receiver(request):
        import json

        posted.append(json.loads(request.content))
        return httpx.Response(200)

    async def scenario():
        monitor = HospitalMonitor()
        async with httpx.AsyncClient(transport=httpx.MockTransport(receiver)) as client:
            seen = await monitor._send_new_alerts(client, "http://webhook", set())
            for _ in range(5):
                monitor.record_request("POST", "/sessions/{session_id}/chat", 503, 90)
            seen = await monitor._send_new_alerts(client, "http://webhook", seen)
            await monitor._send_new_alerts(client, "http://webhook", seen)
        assert monitor.snapshot()["webhook"] == {"delivered": 1}

    asyncio.run(scenario())
    assert posted == [{"service": "echomind-hospital", "alerts": ["high_http_5xx_rate"]}]


def test_trace_lookup_is_bounded_redacted_and_session_scoped():
    with TestClient(create_app(HospitalBooking(today=date(2026, 12, 11)))) as client:
        one, another = ("/sessions/" + client.post("/sessions").json()["session_id"] for _ in range(2))
        reply = client.post(one + "/chat", json={"message": "怎么退号？PRIVATE-TRACE"}).json()
        req_id = reply["request_id"]
        assert client.get(another + "/trace/tool/" + req_id).status_code == 404
        assert client.get(another + "/trace/tools").json() == {"items": []}
        found = client.get(one + "/trace/tool/" + req_id)
        assert found.status_code == 200 and found.headers["cache-control"] == "no-store"
        assert found.json()["request_id"] == req_id and "PRIVATE-TRACE" not in found.text
        assert len(client.get(one + "/trace/tools?limit=1").json()["items"]) == 1

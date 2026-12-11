import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from workflows.shenzhen_guides import OFFICIAL_GUIDES, ShenzhenGuides
from workflows.shenzhen_schedule import PublicSchedule


def test_public_schedule_is_hidden_and_not_initialized_by_default(monkeypatch):
    monkeypatch.delenv("ECHOMIND_HOSPITAL_PUBLIC_SCHEDULE_ENABLED", raising=False)

    def unexpected_schedule():
        raise AssertionError("disabled adapter must not be initialized")

    monkeypatch.setattr("workflows.shenzhen_schedule.PublicSchedule", unexpected_schedule)
    with TestClient(create_app()) as client:
        for path in ("/public-schedule", "/public-schedule/data?department=口腔科", "/public-schedule/guides"):
            assert client.get(path).status_code == 404
        assert "/public-schedule" not in client.get("/openapi.json").text
        dashboard = client.get("/").text
        assert "示例医院" in dashboard
        assert "深圳市中医院" not in dashboard
        assert 'href="/public-schedule"' not in dashboard
        assert client.get("/catalog").json()["hospital"] == "示例医院"


def test_enabled_public_schedule_replays_fixed_snapshot_without_touching_simulation(monkeypatch):
    monkeypatch.setenv("ECHOMIND_HOSPITAL_PUBLIC_SCHEDULE_ENABLED", "true")
    snapshot = Path(__file__).with_name("fixtures") / "shenzhen_schedule_snapshot.json"
    requests = []

    def replay(department, doctor):
        requests.append((department, doctor))
        return json.loads(snapshot.read_text(encoding="utf-8"))

    schedule = PublicSchedule(fetch=replay, now=lambda: datetime(2026, 12, 10, 17, tzinfo=timezone.utc), clock=lambda: 0)
    with TestClient(create_app(public_schedule=schedule)) as client:
        path = "/public-schedule/data"
        assert client.get(path).status_code == 422
        assert client.get(path, params={"department": "口腔科", "date": "invalid"}).status_code == 422
        assert client.get(path, params={"department": "<b>invalid</b>"}).status_code == 422
        assert not requests
        response = client.get(path, params={"department": " 口腔科 ", "date": "2026-12-11"})
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.json()["published_at"] is None
        assert [row["doctor"] for row in response.json()["rows"]] == ["示例医师甲"]
        throttled = client.get(path, params={"department": "针灸科"})
        assert throttled.json()["status"] == "rate_limited"
        assert throttled.json()["rows"] == []
        assert requests == [("口腔科", "")]
        assert client.get("/health").json() == {"simulation": True, "mode": "offline"}
        public_page = client.get("/public-schedule")
        assert public_page.status_code == 200
        assert "非官方演示，与深圳市中医院无关。数据可能过期" in public_page.text
        assert '/public-schedule' in client.get("/").text


def test_guide_returns_only_a_verified_official_card(monkeypatch):
    monkeypatch.setenv("ECHOMIND_HOSPITAL_PUBLIC_SCHEDULE_ENABLED", "true")
    class PublicKnowledge:
        def search(self, _query, *, top_k):
            assert top_k == len(OFFICIAL_GUIDES)
            return [{"title": OFFICIAL_GUIDES["booking"]["title"], "content": OFFICIAL_GUIDES["booking"]["text"]}]

    with TestClient(create_app(public_guides=ShenzhenGuides(PublicKnowledge()))) as client:
        assert client.get("/public-schedule/guides").json() == {
            "citations": [OFFICIAL_GUIDES["booking"]], "retrieval_backend": "chromadb",
        }
        assert client.get("/public-schedule/guides?topic=schedule").json() == {
            "citations": [OFFICIAL_GUIDES["schedule"]], "retrieval_backend": "official_source_card",
        }
        assert client.get("/public-schedule/guides?topic=other").status_code == 404

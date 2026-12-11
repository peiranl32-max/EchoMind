from datetime import date

from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from workflows.shenzhen_guides import OFFICIAL_GUIDES, ShenzhenGuides


def test_public_schedule_route_validates_without_touching_simulation():
    requests = []

    class Schedule:
        def search(self, **filters):
            requests.append(filters)
            return {"status": "ok", "rows": [], "published_at": None}

    with TestClient(create_app(public_schedule=Schedule())) as client:
        path = "/public-schedule/data"
        assert client.get(path).status_code == 422
        assert client.get(path, params={"department": "口腔科", "date": "invalid"}).status_code == 422
        assert client.get(path, params={"department": "<b>invalid</b>"}).status_code == 422
        assert not requests
        response = client.get(path, params={"department": " 口腔科 ", "date": "2026-12-13"})
        assert response.json() == {"status": "ok", "rows": [], "published_at": None}
        assert requests == [{"department": "口腔科", "doctor": "", "day": date(2026, 12, 13)}]
        assert client.get("/health").json() == {"simulation": True, "mode": "offline"}
        assert client.get("/public-schedule").status_code == 200
        assert '/public-schedule' in client.get("/").text


def test_guide_returns_only_a_verified_official_card():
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

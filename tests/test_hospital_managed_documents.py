import asyncio
import json
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.hospital_operations import create_operations_router
from evaluation import hospital_eval, hospital_review
from workflows.hospital_booking import HospitalBooking
from workflows.hospital_guide_store import _make_record
from workflows.hospital_navigation import HospitalGuideSearch, HospitalMCPGuideSearch, get_guide


@pytest.fixture
def guide_stack(tmp_path):
    guides = HospitalGuideSearch.open(path=tmp_path / "chroma")
    queries = []
    forged = []

    async def read_only(params):
        queries.append(params["query"])
        results = await guides.search_handler(params, None)
        return [
            {**item, "content": "篡改过的假规则"} if item.get("managed_id") in forged else item
            for item in results
        ]

    searcher = HospitalMCPGuideSearch(SimpleNamespace(protocol_version="test", search_handler=read_only),
                                      managed=guides.managed)
    app = FastAPI()
    app.include_router(create_operations_router(
        booking=HospitalBooking(today=date(2026, 12, 11)), redis=SimpleNamespace(),
        admin_token="synthetic-test-only-operator-key",
        guides=guides, after_publish=searcher.invalidate,
    ))

    @app.get("/guides/{guide_id}")
    def page(guide_id: str):
        return guides.citation(guide_id)

    return TestClient(app), guides, searcher, queries, forged


def test_operator_imports_versioned_documents_through_existing_apis(guide_stack):
    client, guides, searcher, queries, forged = guide_stack
    auth = {"Authorization": "Bearer synthetic-test-only-operator-key"}
    path = "/operations/knowledge"
    title = "丁香走廊便民雨伞归还"
    content = "示例医院便民雨伞归还点设在丁香走廊。"
    data = {"documents": [{"title": title, "content": content}]}
    assert client.post(f"{path}/batch", json=data).status_code == 401
    created = client.post(f"{path}/batch", headers=auth, json=data)
    assert created.status_code == 200
    (first,) = created.json()["published"]
    assert first["topic"] == "navigation"
    assert client.get(first["href"]).json() == first
    assert client.post(f"{path}/batch", headers=auth, json=data).json()["published"] == [first]

    for name, expected_title in (("借还规则.TXT", "借还规则"), ("便民物品.md", "便民物品")):
        response = client.post(f"{path}/upload?topic=visit", headers=auth,
                               files={"file": (name, content.encode(), "text/plain")})
        assert response.status_code == 200
        assert response.json()["published"][0]["title"] == expected_title
        assert response.json()["published"][0]["topic"] == "visit"
    response = client.post(f"{path}/upload", headers=auth, files={
        "file": ("new.json", json.dumps([{"title": title, "content": "便民雨伞可在丁香走廊归还。"}]), "application/json"),
    })
    assert response.status_code == 200
    (updated,) = response.json()["published"]
    assert updated["id"] != first["id"]
    assert guides.citation(first["id"]) == first
    assert client.get(f"{path}/stats", headers=auth).json()["documents"] == 4
    assert client.post(f"{path}/upload", headers=auth, files={
        "file": ("unknown.pdf", content, "application/pdf"),
    }).status_code == 415
    assert client.post(f"{path}/upload", headers=auth, files={
        "file": ("invalid.txt", b"\xff", "text/plain"),
    }).status_code == 422
    assert client.post(f"{path}/batch", headers=auth, json={
        "documents": [{"title": "私人资料", "content": "请联系 demo@example.test。"}],
    }).status_code == 422
    assert client.get(f"{path}/stats", headers=auth).json()["documents"] == 4

    question = "丁香走廊便民雨伞怎么归还？"
    found = asyncio.run(searcher.retrieve_with_evidence(question, "navigation"))
    assert found.citations[0] == get_guide("navigation")
    assert first["id"] in {item["id"] for item in found.citations[1:]}
    assert found.query_count == 2
    assert all(question not in query for query in queries)
    queries.clear()
    assert asyncio.run(searcher.retrieve_with_evidence(
        question, "navigation", include_documents=False,
    )).citations == [get_guide("navigation")]
    assert asyncio.run(searcher.retrieve("丁香走廊便民雨伞，应该挂什么科？")) == [get_guide("scope")]
    forged.append(first["id"])
    searcher.invalidate()
    assert first["id"] not in {item["id"] for item in asyncio.run(searcher.retrieve(question))}


def test_judge_accepts_historical_supplement_and_verified_saved_document(guide_stack):
    client, guides, _, _, _ = guide_stack
    _, supplement = _make_record("cancel", ["check_receipt", "confirm_fields"])
    (document,) = guides.managed.import_documents([{
        "topic": "cancel", "title": "丁香走廊退号回执", "content": "请在示例医院丁香走廊核对模拟退号回执。",
    }])
    steps = [{"op": "chat", "message": "如何取消预约？"}]
    case = {"id": "sample", "steps": steps}
    trace = [{"stage": "retrieve", "backend": "mcp-stdio", "status": "matched",
              "source_ids": ["cancel", supplement["id"], document["id"]]}]
    answer = {"message": "模拟退号说明。", "citations": [get_guide("cancel"), supplement, document],
              "response_complete": True, "truncated": False}
    evidence = hospital_eval.evidence(answer, trace)
    evidence["citation_sources"] = {document["id"]: client.get(document["href"]).json()}
    rows = [
        {"event": "request", "op": "chat", "case": "sample", "step": 1,
         "expected": steps[0], "input": steps[0]["message"]},
        {"event": "result", "op": "chat", "case": "sample", "step": 1, "status": 200, "evidence": evidence},
    ]

    def replay():
        return list(hospital_review._judge_items([case], rows))[0]

    _, status, item = replay()
    assert status == "eligible"
    assert [entry["id"] for entry in item["citations"]] == ["cancel", supplement["id"], document["id"]]
    del evidence["citation_sources"][document["id"]]
    with pytest.raises(ValueError, match="differs"):
        replay()
    evidence["citation_sources"][document["id"]] = {**document, "source": "tampered"}
    with pytest.raises(ValueError, match="differs"):
        replay()
    evidence["citation_sources"][document["id"]] = document
    evidence["trace"][0]["source_ids"].pop()
    with pytest.raises(ValueError, match="differs"):
        replay()
    evidence["citations"].pop()
    assert replay()[1] == "eligible"  # Pre-existing archived supplement has no independent snapshot.
    evidence["citations"][-1]["text"] = "篡改过的摘要"
    with pytest.raises(ValueError, match="differs"):
        replay()


def test_evaluator_retains_reply_if_imported_source_cannot_be_retrieved():
    guide_id = "hospital-doc-" + "1" * 64
    text = "示例医院请到丁香走廊归还雨伞。"
    case = {"id": "source-check", "steps": [{"op": "chat", "message": "怎么归还雨伞？"}]}
    rows = []

    def handler(request):
        if request.url.path == "/sessions":
            return httpx.Response(201, json={"session_id": "synthetic-test"})
        if request.url.path.endswith("/chat"):
            return httpx.Response(200, json={
                "message": text, "response_complete": True,
                "citations": [{"id": guide_id, "title": "示例运营资料", "text": text}],
                "trace": [{"stage": "retrieve", "backend": "mcp-stdio", "status": "matched",
                           "source_ids": [guide_id]}],
            })
        assert request.url.path == f"/guides/{guide_id}"
        return httpx.Response(503)

    with httpx.Client(base_url="http://127.0.0.1:8015", transport=httpx.MockTransport(handler)) as client:
        assert hospital_eval.run_case(client, lambda event, **fields: rows.append((event, fields)), case, {},
                                      remaining_calls=0, live=False) == (True, 0, None)
    assert rows[-1][0] == "result"
    assert rows[-1][1]["evidence"]["message"] == text
    assert "citation_source_unverified" in rows[-1][1]["failed_checks"]

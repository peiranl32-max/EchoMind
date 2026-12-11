import asyncio
import json
from datetime import date
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.hospital_operations import create_operations_router
from echomind_tools.protocol import MCPToolError
from workflows.hospital_booking import HospitalBooking
from workflows.hospital_guide_store import HospitalGuideStore
from workflows.hospital_navigation import HospitalGuideSearch, HospitalGuideUnavailable, HospitalMCPGuideSearch


class MemoryCollection:
    def __init__(self):
        self.rows = {}

    def upsert(self, *, ids, documents, embeddings):
        self.rows.update(zip(ids, documents, strict=True))

    def get(self, *, ids, include):
        keys = [key for key in ids if key in self.rows]
        return {"ids": keys, "documents": [self.rows[key] for key in keys]}

    def count(self):
        return len(self.rows)


class MemoryQueue:
    def __init__(self):
        self.rows = {}
        self.queued = {}

    async def get(self, key):
        return self.rows.get(key)

    async def mget(self, keys):
        return [self.rows.get(key) for key in keys]

    async def zrevrangebyscore(self, _key, _maximum, _minimum, *, start, num):
        return list(self.queued)[start:start + num]

    def pipeline(self, **_):
        store = self

        class Pipeline:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                pass

            async def watch(self, *_):
                pass

            async def get(self, key):
                return await store.get(key)

            def multi(self):
                pass

            def set(self, key, value, *, ex):
                assert ex > 0
                store.rows[key] = value

            def zremrangebyscore(self, *_):
                pass

            def zadd(self, _key, entries):
                store.queued.update(entries)

            def zrem(self, _key, task_id):
                store.queued.pop(task_id, None)

            async def execute(self):
                pass

        return Pipeline()


def test_operator_controls_publishing_and_private_durable_handoff():
    collection = MemoryCollection()
    redis = MemoryQueue()
    booking = HospitalBooking(today=date(2026, 12, 11))
    own = booking.new_session()["session_id"]
    other = booking.new_session()["session_id"]
    booking.update_context(own, campus="east", department="dental", date="2026-12-12")
    invalidations = []
    token = "a-fake-operator-token-for-offline-tests"
    auth = {"Authorization": "Bearer " + token}

    def make_app(secret):
        app = FastAPI()
        guides = HospitalGuideSearch(None, HospitalGuideStore(collection))
        app.include_router(create_operations_router(
            booking=booking, redis=redis, admin_token=secret, guides=guides,
            after_publish=lambda: invalidations.append(True),
        ))
        return TestClient(app), guides

    disabled, _ = make_app("")
    assert disabled.get("/operations/capabilities").json() == {"handoff": False}
    assert disabled.get("/operations/knowledge/stats", headers=auth).status_code == 503
    client, guides = make_app(token)
    assert client.get("/operations/knowledge/stats").status_code == 401
    body = {"guides": [{"topic": "cancel", "notes": ["check_receipt"]}]}
    result = client.post("/operations/knowledge/batch", headers=auth, json=body)
    assert result.status_code == 200
    first = result.json()["published"][0]
    body["guides"][0]["notes"] = ["confirm_fields"]
    result = client.post("/operations/knowledge/upload", headers=auth, files={
        "file": ("guide.json", json.dumps(body), "application/json"),
    })
    assert result.status_code == 200
    second = result.json()["published"][0]
    assert guides.citation(first["id"]) == first
    assert guides.managed.active("cancel") == second
    assert first["id"] != second["id"]
    assert len(invalidations) == 2
    assert client.get("/operations/knowledge/stats", headers=auth).json()["versions"] == 2
    assert client.post("/operations/knowledge/batch", headers=auth, json={
        "guides": [{"topic": "cancel", "notes": ["任意外部规则"]}],
    }).status_code == 422
    assert client.post("/operations/knowledge/upload", headers=auth, files={
        "file": ("large.json", "A" * 20_000, "application/json"),
    }).status_code == 413

    start = f"/sessions/{own}/handoffs"
    submit = {"reason": "booking_state", "request_id": str(uuid4())}
    opened = client.post(start, json=submit)
    assert opened.status_code == 201
    task = opened.json()
    assert task["status"] == "waiting_review"
    assert task["summary"] == {
        "request": "核对预约状态", "context": {"campus": "east", "department": "dental", "date": "2026-12-12"},
        "appointment_status": "none",
    }
    assert client.post(start, json=submit).json()["id"] == task["id"]
    assert client.get(f"/sessions/{other}/handoffs/{task['id']}").status_code == 404
    assert client.post(f"{start}/{task['id']}/resume", json={"revision": 0}).status_code == 409

    reopened, _ = make_app(token)
    operator = f"/operations/handoffs/{task['id']}/review"
    assert reopened.get("/operations/handoffs", headers=auth).json()["tasks"] == [task]
    decision = {"revision": 0, "decision": "continue"}
    assert reopened.post(operator, json=decision).status_code == 401
    reviewed = reopened.post(operator, headers=auth, json=decision).json()
    assert reviewed["status"] == "ready"
    assert reopened.post(operator, headers=auth, json=decision).json() == reviewed
    assert reopened.post(operator, headers=auth, json={"revision": 0, "decision": "stop"}).status_code == 409
    assert reopened.get("/operations/handoffs", headers=auth).json()["tasks"] == []
    completed = reopened.post(f"{start}/{task['id']}/resume", json={"revision": 1}).json()
    assert completed["status"] == "completed"
    assert reopened.get(f"{start}/{task['id']}").json() == completed
    assert booking.state(own)["appointment"] is None


def test_mcp_cache_breaker_and_revision_verification_maintain_canonical_guards():
    async def scenario():
        docs = HospitalGuideSearch.seed_documents()
        store = HospitalGuideStore(MemoryCollection())
        (active,) = store.publish([{"topic": "cancel", "notes": ["check_receipt"]}])
        seen = []
        fail = False

        async def search(params):
            seen.append(params)
            if fail:
                raise MCPToolError("mock_failure")
            return [*docs, {"managed_id": active["id"], "title": active["title"], "content": active["text"]}]

        searcher = HospitalMCPGuideSearch(SimpleNamespace(protocol_version="test", search_handler=search),
                                          managed=store)
        out = await searcher.retrieve("怎么取消预约", "cancel")
        assert [source["id"] for source in out] == ["cancel", active["id"]]
        assert await searcher.retrieve("怎么取消预约", "cancel") == out
        assert len(seen) == 1

        (latest,) = store.publish([{"topic": "cancel", "notes": ["confirm_fields"]}])
        # A stale MCP/cache revision can no longer be quoted, even before explicit invalidation.
        assert [source["id"] for source in await searcher.retrieve("怎么取消预约", "cancel")] == ["cancel"]
        active = latest
        searcher.invalidate()
        out = await searcher.retrieve("怎么取消预约", "cancel")
        assert [source["id"] for source in out] == ["cancel", latest["id"]]
        assert len(seen) == 2

        fail = True
        for _ in range(4):
            with pytest.raises(HospitalGuideUnavailable, match="暂时"):
                await searcher.retrieve("查看预约", "booking")
        assert len(seen) == 5
        assert searcher.stats()["circuit_state"] == "open"
        assert searcher.stats()["cache_hits"] == 2
        assert searcher.stats()["mcp_attempts"] == 5

    asyncio.run(scenario())

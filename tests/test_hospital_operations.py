import asyncio
import json
from datetime import date
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.hospital_demo import create_app
from api.hospital_operations import HospitalHandoffs, create_operations_router
from echomind_tools.protocol import MCPToolError
from workflows.hospital_booking import BookingUnavailable, HospitalBooking
from workflows.hospital_guide_store import HospitalGuideStore
from workflows.hospital_navigation import HospitalGuideSearch, HospitalGuideUnavailable, HospitalMCPGuideSearch, get_guide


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


def test_automatic_handoff_collects_fields_and_resumes_only_failed_read_after_restart(monkeypatch):
    redis = MemoryQueue()
    booking = HospitalBooking(today=date(2026, 12, 11))
    own = booking.new_session()["session_id"]
    other = booking.new_session()["session_id"]
    booking.update_context(own, campus="east", department="dental", date="2026-12-12")
    booked = next(slot for slot in booking.search("east", "dental", "2026-12-12") if slot["remaining"])
    booking.select(own, booked["id"])
    confirmed = booking.confirm(own, booked["id"])["appointment"]
    booking.update_context(own, campus="east", department="dental", date="2026-12-12")
    token = "a-fake-operator-token-for-offline-tests"
    auth = {"Authorization": "Bearer " + token}
    base = f"/sessions/{other}"
    calls = []
    actual = booking.availability

    def flaky_availability(**fields):
        calls.append(fields)
        if len(calls) == 1:
            raise BookingUnavailable("offline fault injection")
        return actual(**fields)

    monkeypatch.setattr(booking, "availability", flaky_availability)

    def make_client():
        tasks = HospitalHandoffs(redis, booking=booking)
        return TestClient(create_app(booking, handoffs=tasks, operations=create_operations_router(
            booking=booking, redis=redis, admin_token=token, guides=None, handoffs=tasks,
        )))

    client = make_client()
    informational = client.post(base + "/chat", json={"message": "怎么取消预约？"}).json()
    assert not informational.get("handoff")
    start = client.post(base + "/chat", json={"message": "刚才抢号失败，麻烦核对一下号源。"}).json()["handoff"]
    assert start["status"] == "collecting_fields"
    assert start["missing_fields"] == ["campus", "department", "date"]
    path = base + f"/handoffs/{start['id']}"
    assert client.post(path + "/retry", json={"revision": start["revision"]}).status_code == 409
    assert client.post(path + "/fields", json={"revision": start["revision"], "campus": "private-note"}).status_code == 422
    incomplete = client.post(base + "/chat", json={"message": "东院区口腔科"}).json()["handoff"]
    assert incomplete["missing_fields"] == ["date"]
    failed = client.post(base + "/chat", json={"message": "明天"}).json()["handoff"]
    assert failed["status"] == "retry_required"
    assert failed["attempts"] == 1 and failed["evidence"] is None
    assert client.get("/operations/handoffs", headers=auth).json()["tasks"] == []
    assert client.post(f"/operations/handoffs/{start['id']}/review", headers=auth, json={
        "revision": failed["revision"], "decision": "continue",
    }).status_code == 409
    assert client.get(f"/sessions/{own}/handoffs/{start['id']}").status_code == 404

    restarted = make_client()
    assert restarted.get(base + "/handoffs/current").json()["task"] == failed
    body = {"revision": failed["revision"]}
    recovered = restarted.post(path + "/retry", json=body).json()
    assert recovered["status"] == "waiting_review"
    assert recovered["attempts"] == 2 and recovered["evidence"]["kind"] == "slot_inventory"
    assert restarted.post(path + "/retry", json=body).json() == recovered
    assert calls == [{"campus": "east", "department": "dental", "date": "2026-12-12"}] * 2
    assert restarted.get("/operations/handoffs", headers=auth).json()["tasks"] == [recovered]
    reviewed = restarted.post(f"/operations/handoffs/{start['id']}/review", headers=auth, json={
        "revision": recovered["revision"], "decision": "continue",
    }).json()
    completed = restarted.post(path + "/resume", json={"revision": reviewed["revision"]}).json()
    assert completed["status"] == "completed"
    assert booking.state(own)["appointment"] == confirmed
    assert booking.state(other)["appointment"] is None


def test_automatic_guide_handoff_stops_after_three_failed_verifications():
    async def scenario():
        async def missing_citation(*args, **kwargs):
            return SimpleNamespace(citations=[])

        booking = HospitalBooking(today=date(2026, 12, 11))
        state = booking.new_session()
        session = state["session_id"]
        service = HospitalHandoffs(MemoryQueue(), booking=booking, guide_check=missing_citation)
        for message in ("如果改期失败怎么办", "不用核对预约", "怎么申请复核预约状态？", "怎么查找和核对预约确认单？",
                        "挂号后请帮我核对用药"):
            assert await service.chat_turn(session, message, state, {}) is None
        task, _ = await service.chat_turn(session, "办理指南有冲突，帮我核对一下指南。", state, {})
        assert task["status"] == "retry_required"
        for expected in ("retry_required", "stopped"):
            task = await service.retry(task["id"], task["revision"], session)
            assert task["status"] == expected
        assert task["attempts"] == 3
        assert task["evidence"] is None
        assert not await service.queue()

    asyncio.run(scenario())


def test_handoff_retries_interrupted_checkpoint_after_lease(monkeypatch):
    async def scenario():
        import workflows.hospital_handoffs as handoffs_module

        started = asyncio.Event()
        never_complete = asyncio.Event()
        clock = [1000]

        async def interrupted_check(*args, **kwargs):
            started.set()
            await never_complete.wait()

        async def restored_check(_question, intent, *, exact):
            assert intent == "cancel" and exact
            return SimpleNamespace(citations=[get_guide(intent)])

        monkeypatch.setattr(handoffs_module, "time", lambda: clock[0])
        booking = HospitalBooking(today=date(2026, 12, 11))
        redis = MemoryQueue()
        state = booking.new_session()
        session = state["session_id"]
        service = HospitalHandoffs(redis, booking=booking, guide_check=interrupted_check)
        turn = asyncio.create_task(service.chat_turn(session, "取消预约的指南有误，需要核对。", state, {}))
        await asyncio.wait_for(started.wait(), timeout=1)
        checkpoint = await service.current(session)
        assert checkpoint["status"] == "checking"
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        restarted = HospitalHandoffs(redis, booking=booking, guide_check=restored_check)
        with pytest.raises(HTTPException) as lease_held:
            await restarted.retry(checkpoint["id"], checkpoint["revision"], session)
        assert lease_held.value.status_code == 409
        clock[0] = checkpoint["retry_available_at"] + 1
        resumed = await restarted.retry(checkpoint["id"], checkpoint["revision"], session)
        assert resumed["status"] == "waiting_review"
        assert resumed["evidence"] == {"kind": "verified_guide", "source_id": "cancel"}
        assert resumed["attempts"] == 2

    asyncio.run(scenario())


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

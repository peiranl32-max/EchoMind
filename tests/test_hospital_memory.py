import asyncio
import json
from datetime import date

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from api.hospital_demo import create_app
from memory.hospital_memory import HospitalMemory
from memory.working_memory import working_key
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking


class MemoryRedis:
    def __init__(self):
        self.lists = {}
        self.hashes = {}
        self.ttls = {}
        self.failure = None

    class Pipeline:
        def __init__(self, redis, transaction):
            self.redis = redis
            self.transaction = transaction
            self.commands = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def __getattr__(self, name):
            def add(*args):
                self.commands.append((name, args))
            return add

        async def execute(self):
            assert self.transaction
            await asyncio.sleep(0)
            if self.redis.failure:
                raise self.redis.failure
            return [getattr(self.redis, name)(*args) for name, args in self.commands]

    def pipeline(self, *, transaction):
        return self.Pipeline(self, transaction)

    def lpush(self, key, value):
        self.lists.setdefault(key, []).insert(0, value)

    def ltrim(self, key, start, end):
        self.lists[key] = self.lists[key][start:end + 1]

    def lrange(self, key, start, end):
        return [value.encode() for value in self.lists.get(key, [])[start:end + 1]]

    def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value

    def hdel(self, key, field):
        self.hashes.get(key, {}).pop(field, None)

    def hgetall(self, key):
        return {field.encode(): value.encode() for field, value in self.hashes.get(key, {}).items()}

    def expire(self, key, ttl):
        self.ttls[key] = ttl

    async def delete(self, *keys):
        for key in keys:
            for storage in (self.lists, self.hashes, self.ttls):
                storage.pop(key, None)


def test_history_is_bounded_private_and_recalls_relevant_older_summary():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)
    old = {"campus": "west", "department": "dental", "date": "2026-12-13"}
    expected = {"intent": "cancel", "context": old, "actions": ["cancel_booking"]}

    async def exercise():
        recent_key = working_key("echomind-hospital-demo", "patient")
        redis.lpush(recent_key, json.dumps({"content": "recent"}))
        for day in range(1, 29):
            await memory.record("patient", intent="availability", context={"date": f"2026-11-{day:02}"})
        for _ in range(2):
            await memory.record("patient", intent="cancel", context={**old, "user_text": "private-text"},
                                tools=("cancel_booking", "private-text", "cancel_booking"))
        for day in range(16, 25):
            await memory.record("patient", intent="navigation", context={"date": f"2026-12-{day:02}"})
        assert (await memory.read("other")) == {"summaries": [], "preferences": {}}
        await redis.delete(recent_key)
        recent = await HospitalMemory(redis).read("patient", intent="cancel")
        assert len(recent["summaries"]) == 6
        assert recent["summaries"][0] == expected
        assert recent["summaries"][1]["context"]["date"] == "2026-12-24"
        assert (await memory.read("patient"))["summaries"][0]["context"]["date"] == "2026-12-24"
        assert (await memory.read("patient", action="cancel_booking"))["summaries"] == [expected]
        assert recent["summaries"].count(expected) == 1
        assert not recent["preferences"]

    asyncio.run(exercise())
    records, = redis.lists.values()
    assert len(records) == 32
    assert all("private-text" not in item for item in records)
    assert set(redis.ttls.values()) == {30 * 24 * 60 * 60}


def test_explicit_preferences_patch_concurrently_and_clear_only_session_memory():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)

    async def exercise():
        await asyncio.gather(
            memory.set_preferences("patient", {"campus": "west"}),
            memory.set_preferences("patient", {"department": "eye"}),
        )
        await memory.set_preferences("other", {"campus": "east"})
        assert (await memory.read("patient"))["preferences"] == {"campus": "west", "department": "eye"}
        with pytest.raises(ValueError, match="simulated campuses"):
            await memory.set_preferences("patient", {"campus": "east", "name": "private-text"})
        with pytest.raises(ValueError, match="simulated campuses"):
            await memory.set_preferences("patient", {"department": "private-text"})
        assert (await memory.read("patient"))["preferences"] == {"campus": "west", "department": "eye"}
        assert await memory.set_preferences("patient", {"campus": None}) == {"department": "eye"}
        await memory.record("patient", intent="cancel", context={"date": "2026-12-13"})
        recent = working_key("echomind-hospital-demo", "patient")
        other_recent = working_key("echomind-hospital-demo", "other")
        redis.lpush(recent, "recent")
        redis.lpush(other_recent, "other")
        await memory.clear("patient", recent)
        assert await memory.read("patient") == {"summaries": [], "preferences": {}}
        assert (await memory.read("other"))["preferences"] == {"campus": "east"}
        assert not redis.lrange(recent, 0, 0)
        assert redis.lrange(other_recent, 0, 0) == [b"other"]

    asyncio.run(exercise())


def test_old_or_malformed_redis_rows_do_not_return_unapproved_fields():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)

    async def exercise():
        await memory.record("patient", intent="booking", context={})
        records, = redis.lists.values()
        records[0] = json.dumps({"intent": "booking", "context": {"campus": "invalid", "date": "2026-99-99"},
                                 "actions": ["select_slot", "raw data"], "user_input": "raw data"})
        result = await memory.read("patient")
        assert result["summaries"] == [{"intent": "booking", "context": {}, "actions": ["select_slot"]}]
        records[0] = "malformed"
        with pytest.raises(ValueError):
            await memory.read("patient")
        redis.failure = RedisError("unavailable")
        with pytest.raises(RedisError, match="unavailable"):
            await memory.read("patient")

    asyncio.run(exercise())


def test_memory_api_applies_explicit_preferences_and_clears_only_one_session():
    redis = MemoryRedis()
    booking = HospitalBooking(today=date(2026, 12, 11))
    memory = HospitalMemory(redis)
    with TestClient(create_app(booking, agents=HospitalAgents(), long_memory=memory)) as client:
        first, other = ("/sessions/" + client.post("/sessions").json()["session_id"] for _ in range(2))
        for session, campus in ((first, "west"), (other, "east")):
            response = client.put(session + "/preferences", json={"campus": campus, "department": "dental"})
            assert response.status_code == 200
            assert response.json()["preferences"] == {"campus": campus, "department": "dental"}

        assert client.get(first).json()["context"] == {"campus": None, "department": None, "date": None}
        initial = client.post(first + "/search", json={
            "campus": "east", "department": "general", "date": "2026-12-11",
        })
        assert initial.status_code == 200
        chat = client.post(first + "/chat", json={"message": "按常用院区和科室查号"})
        assert chat.status_code == 200, chat.text
        state = chat.json()
        assert state["context"] == {"campus": "west", "department": "dental", "date": "2026-12-11"}
        assert state["appointment"] is None
        assert any(entry["stage"] == "history_memory" and entry["summary_used"] for entry in state["trace"])
        assert client.get(first + "/memory").json()["summaries"]

        async def later_unrelated_history():
            session_id = first.rsplit("/", 1)[1]
            for day in range(12, 20):
                await memory.record(session_id, intent="booking", context={"date": f"2026-12-{day}"},
                                    tools=("select_slot",))

        asyncio.run(later_unrelated_history())
        assert all(entry["intent"] == "booking" for entry in client.get(first + "/memory").json()["summaries"])
        historical = client.post(first + "/chat", json={"message": "上次查了什么？"}).json()
        assert "西院区、口腔科、2026-12-11" in historical["message"]
        assert historical["context"] == state["context"]
        assert historical["appointment"] is None
        assert client.delete(first + "/memory").status_code == 204
        assert client.get(first + "/memory").json() == {"status": "ok", "summaries": [], "preferences": {}}
        assert client.get(other + "/memory").json()["preferences"] == {"campus": "east", "department": "dental"}
        assert client.get(first).json()["context"] == state["context"]

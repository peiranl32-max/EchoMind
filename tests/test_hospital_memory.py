import asyncio
import json
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from api.hospital_demo import create_app
from memory.hospital_memory import HospitalHistoryIndex, HospitalMemory, historical_search_query, memory_profile_generator
from memory.working_memory import working_key
from workflows.hospital_agents import HospitalAgents
from workflows.hospital_booking import HospitalBooking


class MemoryRedis:
    def __init__(self):
        self.lists = {}
        self.hashes = {}
        self.values = {}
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

    async def set(self, key, value, *, ex, nx):
        if nx and key in self.values:
            return False
        self.values[key] = value
        self.expire(key, ex)
        return True

    def exists(self, key):
        return int(key in self.values)

    def get(self, key):
        return self.values.get(key)

    def eval(self, _script, numkeys, marker, history, payload, limit, ttl):
        assert numkeys == 2
        if self.exists(marker):
            self.lpush(history, payload)
            self.ltrim(history, 0, limit - 1)
            self.expire(marker, ttl)
            self.expire(history, ttl)
            return 1
        return 0

    async def delete(self, *keys):
        for key in keys:
            for storage in (self.lists, self.hashes, self.values, self.ttls):
                storage.pop(key, None)


class ProfileRedis(MemoryRedis):
    def eval(self, script, numkeys, *args):
        if numkeys == 2:
            return super().eval(script, numkeys, *args)
        return self._profile_eval(numkeys, *args)

    async def _profile_eval(self, numkeys, *args):
        if numkeys == 1:
            key, lock = args
            if self.get(key) == lock:
                await self.delete(key)
        else:
            assert numkeys == 4
            marker_key, history_key, lock_key, generated_key, marker, lock, record, ttl, *rows = args
            if (self.get(marker_key) == marker and self.get(lock_key) == lock
                    and self.lrange(history_key, 0, -1) == rows):
                return await self.set(generated_key, record, ex=ttl, nx=False)
        return 0

    def lrange(self, key, start, end):
        end = len(self.lists.get(key, ())) - 1 if end == -1 else end
        return super().lrange(key, start, end)


def test_cross_session_paraphrase_uses_chroma_without_indexing_history_details(tmp_path):
    index = HospitalHistoryIndex.open(path=tmp_path)
    memory = HospitalMemory(MemoryRedis(), history_index=index)

    async def exercise():
        shared = await memory.create_account()
        other = await memory.create_account()
        for department, day in [("dental", "2026-12-12"), ("eye", "2026-12-13")]:
            await memory.record("old", intent="availability",
                                context={"department": department, "date": day, "name": "private-marker"},
                                tools=("search_slots",), profile_key=shared)
        question = "我上回找过牙科，当时是哪天？"
        assert historical_search_query(question)
        result = await memory.read("new", query=question, match_context=True, profile_key=shared)
        assert result["recall_backend"] == "chromadb"
        assert result["summaries"][0]["context"] == {"date": "2026-12-12", "department": "dental"}
        assert not (await memory.read("new", query=question, match_context=True, profile_key=other))["summaries"]
        indexed = index._collection.get(include=["documents", "metadatas"])
        assert len(indexed["ids"]) == 1 and indexed["documents"] == [None]
        assert not any(value in str(indexed) for value in ("2026-12-12", "private-marker", shared, other))

        no_match = await memory.read("new", query="我上回找过心外科，当时是哪天？", match_context=True,
                                     profile_key=shared)
        assert no_match["summaries"] == []
        await memory.clear_profile(shared)
        assert not (await memory.read("new", query=question, match_context=True, profile_key=shared))["summaries"]

    asyncio.run(exercise())


def test_semantic_recall_falls_back_locally_if_chroma_unavailable():
    class UnavailableIndex:
        def rank(self, *_):
            raise RuntimeError("Chroma not running")

    async def exercise():
        memory = HospitalMemory(MemoryRedis(), history_index=UnavailableIndex())
        key = await memory.create_account()
        await memory.record("previous", intent="availability", context={"department": "dental"},
                            tools=("search_slots",), profile_key=key)
        recalled = await memory.read("new", query="我上回找过牙科，当时是哪天？", match_context=True, profile_key=key)
        assert recalled["recall_backend"] == "local"
        assert recalled["summaries"][0]["context"]["department"] == "dental"

    asyncio.run(exercise())


def test_model_profile_is_explicit_bounded_validated_cached_and_revocable():
    attempts = []

    async def create(**request):
        attempts.append(request)
        return SimpleNamespace(content=[{"type": "text", "text": '{"department":"dental"}'}],
                               stop_reason="end_turn", usage={"input_tokens": 62, "output_tokens": 10})

    async def exercise():
        redis = ProfileRedis()
        memory = HospitalMemory(redis, profile_generator=memory_profile_generator(
            SimpleNamespace(messages=SimpleNamespace(create=create)), "test-flash"))
        key = await memory.create_account()
        assert (await memory.refresh_profile(key))["status"] == "empty"
        for day in ("2026-12-12", "2026-12-13"):
            await memory.record("old", intent="availability",
                                context={"department": "dental", "date": day, "name": "private-marker"},
                                tools=("search_slots",), profile_key=key)
        assert "generated" not in (await memory.read("new", profile_key=key))["profile"]
        assert not attempts
        report = await memory.refresh_profile(key)
        profile = {"department": {"value": "dental", "observations": 2}}
        assert report["status"] == "generated" and report["model_calls"] == 1
        assert report["profile"]["generated"] == profile
        assert report["usage"] == {"input_tokens": 62, "output_tokens": 10}
        assert (await memory.read("new", profile_key=key))["profile"]["generated"] == profile
        assert (await HospitalMemory(redis).read("new", profile_key=key))["profile"]["generated"] == profile
        assert (await memory.refresh_profile(key))["status"] == "cached"
        request, = attempts
        assert request["model"] == "test-flash" and request["max_tokens"] == 96 and "tools" not in request
        assert not any(value in str(request) for value in ("2026-12-12", "private-marker", key))
        await memory.record("new", intent="availability", context={"department": "eye"}, tools=("search_slots",),
                            profile_key=key)
        assert "generated" not in (await memory.read("new", profile_key=key))["profile"]
        await memory.clear_profile(key)
        assert (await memory.refresh_profile(key))["status"] == "inactive"
        assert not redis.values

    asyncio.run(exercise())


@pytest.mark.parametrize("stop_reason,text", [
    ("end_turn", '{"department":"unsupported"}'),
    ("end_turn", '{"department":"dental","personal_text":"private"}'),
    ("end_turn", '{"department":"private","department":"dental"}'),
    ("max_tokens", '{"department":"dental"}'),
])
def test_profile_model_cannot_promote_unsupported_generated_values(stop_reason, text):
    async def generate(_):
        return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason=stop_reason, usage=None)

    async def exercise():
        memory = HospitalMemory(ProfileRedis(), profile_generator=generate)
        key = await memory.create_account()
        for _ in range(2):
            await memory.record("old", intent="availability", context={"department": "dental"},
                                tools=("search_slots",), profile_key=key)
        result = await memory.refresh_profile(key)
        assert result["status"] == "invalid" and result["model_calls"] == 1
        assert result["profile"]["favorites"] == {"department": "dental"}
        assert "generated" not in (await memory.read("new", profile_key=key))["profile"]

    asyncio.run(exercise())


def test_profile_refresh_does_not_repeat_model_call_or_recreate_cleared_data():
    async def exercise():
        started, release = asyncio.Event(), asyncio.Event()

        async def generate(_):
            started.set()
            await release.wait()
            return SimpleNamespace(content=[{"type": "text", "text": '{"department":"dental"}'}],
                                   stop_reason="end_turn", usage=None)

        memory = HospitalMemory(ProfileRedis(), profile_generator=generate)
        key = await memory.create_account()
        for _ in range(2):
            await memory.record("old", intent="availability", context={"department": "dental"},
                                tools=("search_slots",), profile_key=key)
        first_request = asyncio.create_task(memory.refresh_profile(key))
        await started.wait()
        concurrent_request = await memory.refresh_profile(key)
        assert concurrent_request == {"status": "busy", "model_calls": 0}
        await memory.clear_profile(key)
        release.set()
        assert (await first_request)["status"] == "changed"
        assert not (await memory.read("new", profile_key=key))["profile"]["active"]

    asyncio.run(exercise())


def test_profile_refresh_api_requires_opt_in_and_keeps_booking_unchanged():
    async def generate(_):
        return SimpleNamespace(content=[{"type": "text", "text": '{"department":"dental"}'}],
                               stop_reason="end_turn", usage={"output_tokens": 9})

    booking = HospitalBooking(today=date(2026, 12, 11))
    memory = HospitalMemory(ProfileRedis(), profile_generator=generate)
    with TestClient(create_app(booking, agents=HospitalAgents(), long_memory=memory)) as client:
        original_session = "/sessions/" + client.post("/sessions").json()["session_id"]
        other_session = "/sessions/" + client.post("/sessions").json()["session_id"]
        profile = {"X-EchoMind-Memory-Key": client.post("/memory/accounts").json()["key"]}
        strangers = {"X-EchoMind-Memory-Key": "f" * 64}
        refresh = "/memory/profile/refresh"
        assert client.post(refresh).status_code == 400
        inactive = client.post(refresh, headers=strangers)
        assert inactive.json()["status"] == "inactive"
        assert inactive.json()["model_calls"] == 0
        for day in ("2026-12-11", "2026-12-12"):
            search = client.post(original_session + "/search", headers=profile, json={
                "campus": "west", "department": "dental", "date": day,
            })
            assert search.status_code == 200
        appointment_before = client.get(other_session).json()
        refreshed = client.post(refresh, headers=profile)
        assert refreshed.headers["Cache-Control"] == "no-store"
        assert refreshed.json()["status"] == "generated"
        assert refreshed.json()["usage"] == {"output_tokens": 9}
        assert client.get(other_session + "/memory", headers=profile).json()["profile"]["generated"] == {
            "department": {"value": "dental", "observations": 2},
        }
        assert client.get(other_session).json() == appointment_before
        assert client.delete("/memory/profile", headers=profile).status_code == 204
        assert "generated" not in client.get(other_session + "/memory", headers=profile).json()["profile"]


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


def test_semantic_recall_promotes_an_older_administrative_record_and_keeps_the_fallback():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)

    async def exercise():
        older = {"campus": "west", "department": "dental", "date": "2026-12-11"}
        newer = {"campus": "east", "department": "eye", "date": "2026-12-12"}
        for context in (older, newer):
            await memory.record("one", intent="availability", context=context, tools=("search_slots",))
        ranked = await memory.read("one", intent="availability", query="口腔科还有号吗？")
        assert ranked["recall"] == "semantic"
        assert ranked["summaries"][0]["context"] == older
        recent = await memory.read("one", query="🦊")
        assert recent["recall"] == "recent"
        assert recent["summaries"][0]["context"] == newer
        targeted = await memory.read("one", action="search_slots", query="先前查口腔科是哪天？", match_context=True)
        assert targeted["recall"] == "filtered"
        assert [item["context"] for item in targeted["summaries"]] == [older]
        missing = await memory.read("one", action="search_slots", query="上次查西院的眼科是哪天？", match_context=True)
        assert missing["recall"] == "filtered"
        assert missing["summaries"] == []
        conflicting = await memory.read("one", action="search_slots", query="先前查口腔科和眼科是哪天？", match_context=True)
        assert conflicting["summaries"] == []
        unsupported = await memory.read("one", action="search_slots", query="上次查西院心外科是哪天？", match_context=True)
        assert unsupported["summaries"] == []
        other = await memory.read("other", query="先前查口腔科是哪天？", match_context=True)
        assert other["summaries"] == []

    asyncio.run(exercise())
    assert historical_search_query("先前查口腔科是哪天？")
    assert historical_search_query("之前查过什么？")
    assert not historical_search_query("先前查过眼科，帮我查明天的号源")
    assert all("哪天" not in row and "🦊" not in row for record_list in redis.lists.values() for row in record_list)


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


def test_browser_opt_in_shares_only_future_safe_searches_and_has_its_own_clear():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)
    key, other_key = "8acd" * 16, "e326" * 16
    original = {"campus": "west", "department": "dental", "date": "2026-12-11"}
    later = {"campus": "east", "department": "eye", "date": "2026-12-12"}

    async def exercise():
        await memory.record("first", intent="availability", context=original, tools=("search_slots",), profile_key=key)
        assert not (await memory.read("new", profile_key=key))["profile"]["active"]
        await memory.enable_profile(key)
        await memory.enable_profile(other_key)
        assert (await memory.read("new", profile_key=key))["summaries"] == []
        for _ in range(33):
            await memory.record("first", intent="availability", context={**original, "text": "RAW_PRIVATE"},
                                tools=("search_slots", "RAW_PRIVATE"), profile_key=key)
        await memory.record("new", intent="availability", context=later, tools=("search_slots",), profile_key=key)
        await memory.record("new", intent="booking", context=later, tools=("confirm_booking",), profile_key=key)
        assert "profile" not in await memory.read("new")
        assert (await memory.read("newer", profile_key=other_key))["summaries"] == []
        assert (await memory.read("newer"))["summaries"] == []
        recovered = await memory.read("newer", query="上次查口腔科是哪天？", match_context=True, profile_key=key)
        assert recovered["summaries"] == [{"intent": "availability", "context": original, "actions": ["search_slots"]}]
        assert recovered["profile"] == {
            "active": True, "favorites": {"campus": "west", "department": "dental"},
            "favorite_counts": {"campus": 31, "department": 31}, "summary_count": 32,
        }
        latest = await memory.read("first", query="上次查了什么？", match_context=True, profile_key=key)
        assert latest["summaries"][0]["context"] == later
        assert not latest["preferences"]
        await memory.clear_profile(key)
        await memory.record("first", intent="availability", context=later, tools=("search_slots",), profile_key=key)
        cleared = await memory.read("newer", profile_key=key)
        assert not cleared["profile"]["active"] and cleared["summaries"] == []
        assert (await memory.read("newer", profile_key=other_key))["profile"]["active"]
        assert (await memory.read("first"))["summaries"]

    asyncio.run(exercise())
    assert all(key not in name and other_key not in name for name in [*redis.lists, *redis.values])
    assert all("RAW_PRIVATE" not in row for records in redis.lists.values() for row in records)


def test_browser_profile_api_isolation_and_revocation():
    redis = MemoryRedis()
    booking = HospitalBooking(today=date(2026, 12, 11))
    memory = HospitalMemory(redis)
    profile = {"X-EchoMind-Memory-Key": "8acd" * 16}
    different = {"X-EchoMind-Memory-Key": "e326" * 16}
    message = {"message": "上次查口腔科是哪天？"}
    with TestClient(create_app(booking, agents=HospitalAgents(), long_memory=memory)) as client:
        one, two = ("/sessions/" + client.post("/sessions").json()["session_id"] for _ in range(2))
        assert client.post("/memory/profile").status_code == 400
        invalid = {"X-EchoMind-Memory-Key": "wrong"}
        assert client.get(two + "/memory", headers=invalid).status_code == 400
        assert client.post("/memory/profile", headers=profile).status_code == 204
        assert client.post("/memory/profile", headers=different).status_code == 204
        search = client.post(one + "/search", headers=profile, json={
            "campus": "west", "department": "dental", "date": "2026-12-11",
        })
        assert search.status_code == 200, search.text
        matched = client.post(two + "/chat", headers=profile, json=message)
        assert matched.status_code == 200, matched.text
        assert "西院区、口腔科、2026-12-11" in matched.json()["message"]
        assert matched.json()["context"]["department"] is None and matched.json()["appointment"] is None
        for headers in ({}, different):
            isolated = client.post(two + "/chat", headers=headers, json=message)
            assert "还没有" in isolated.json()["message"]
        assert client.delete("/memory/profile", headers=profile).status_code == 204
        after = client.get(two + "/memory", headers=profile)
        assert after.json()["profile"]["active"] is False
        assert after.json()["summaries"] == []
        assert after.headers["cache-control"] == "no-store"
        assert profile["X-EchoMind-Memory-Key"] not in after.text


def test_demo_memory_account_recalls_across_independent_clients_and_clear_revokes_it():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)
    booking = HospitalBooking(today=date(2026, 12, 11))
    app = create_app(booking, agents=HospitalAgents(), long_memory=memory)
    first, second = TestClient(app), TestClient(app)
    morning = {"campus": "west", "department": "dental", "date": "2026-12-11"}
    one = "/sessions/" + first.post("/sessions").json()["session_id"]
    two = "/sessions/" + second.post("/sessions").json()["session_id"]

    created = first.post("/memory/accounts")
    assert created.status_code == 201 and created.headers["cache-control"] == "no-store"
    key = created.json()["key"]
    token = {"X-EchoMind-Memory-Key": key}
    assert first.post("/memory/profile", headers=token).status_code == 400
    assert second.get("/memory/accounts/current", headers=token).status_code == 204
    assert first.post(one + "/search", json=morning, headers=token).status_code == 200
    assert second.get(two + "/memory").json()["summaries"] == []
    response = second.get(two + "/memory", headers=token)
    assert response.json()["profile"]["recent_actions"] == {"availability": 1}
    assert response.json()["summaries"][0]["context"] == morning
    assert key not in response.text
    assert second.get(two).json()["appointment"] is None
    assert second.delete("/memory/profile", headers=token).status_code == 204
    assert first.get("/memory/accounts/current", headers=token).status_code == 404
    assert first.post(one + "/search", json=morning, headers=token).status_code == 200
    assert second.get(two + "/memory", headers=token).json()["summaries"] == []
    assert all(key not in item for item in redis.values)

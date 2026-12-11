import asyncio
import json
from types import SimpleNamespace

from memory.hospital_memory import HospitalMemory, _CLAIM_AUTOMATIC_PROFILE, _profile_revision
from memory.hospital_profile_background import HospitalProfileBackground
from test_hospital_memory import ProfileRedis


class BackgroundRedis(ProfileRedis):
    def eval(self, script, numkeys, *args):
        if script == _CLAIM_AUTOMATIC_PROFILE:
            return self._claim(*args)
        return super().eval(script, numkeys, *args)

    async def _claim(self, marker_key, history_key, lock_key, attempt_key, marker, lock, revision, ttl, *rows):
        if (self.get(marker_key) != marker or self.get(lock_key) != lock
                or self.lrange(history_key, 0, -1) != list(rows)):
            return -1
        if self.get(attempt_key) == revision:
            return 0
        await self.set(attempt_key, revision, ex=ttl, nx=False)
        return 1


async def _record(memory, key, *dates):
    for date in dates:
        await memory.record("past", intent="availability", context={"department": "dental", "date": date},
                            tools=("search_slots",), profile_key=key)


def test_automatic_attempt_is_durable_after_a_failure_without_disabling_manual_refresh():
    calls = []

    async def generate(patterns):
        calls.append(patterns)
        if len(calls) == 1:
            raise RuntimeError("provider unavailable")
        return SimpleNamespace(content=[{"type": "text", "text": '{"department":"dental"}'}],
                               stop_reason="end_turn")

    async def exercise():
        redis = BackgroundRedis()
        first = HospitalMemory(redis, profile_generator=generate)
        key = await first.create_account()
        await _record(first, key, "2026-12-11")
        assert (await first.refresh_profile(key, automatic=True))["status"] == "empty"
        await _record(first, key, "2026-12-12")
        failure = await first.refresh_profile(key, automatic=True)
        assert failure["status"] == "unavailable" and failure["model_calls"] == 1
        reopened = HospitalMemory(redis, profile_generator=generate)
        assert await reopened.refresh_profile(key, automatic=True) == {"status": "unchanged", "model_calls": 0}
        manual = await reopened.refresh_profile(key)
        assert manual["status"] == "generated" and manual["model_calls"] == 1
        cached = await reopened.refresh_profile(key, automatic=True)
        assert cached["status"] == "cached" and cached["model_calls"] == 0
        await reopened.clear_profile(key)
        assert await reopened.refresh_profile(key, automatic=True) == {"status": "inactive", "model_calls": 0}
        assert list(calls) == [{"department": {"dental": 2}, "intent": {"availability": 2}}] * 2

    asyncio.run(exercise())


def test_automatic_profile_uses_evidence_counts_instead_of_date_only_changes_and_reads_old_cache():
    calls = []

    async def generate(patterns):
        calls.append(patterns)
        return SimpleNamespace(content=[{"type": "text", "text": '{"department":"dental"}'}],
                               stop_reason="end_turn")

    async def exercise():
        redis = BackgroundRedis()
        memory = HospitalMemory(redis, profile_generator=generate)
        key = await memory.create_account()
        await _record(memory, key, *["2026-12-12"] * 32)
        _, history, _, generated = memory._generated_keys(key)
        rows = redis.lrange(history, 0, -1)
        await redis.set(generated, json.dumps({
            "revision": _profile_revision(rows), "content": '{"department":"dental"}',
        }), nx=True, ex=30)
        assert (await memory.refresh_profile(key, automatic=True))["status"] == "cached"

        await _record(memory, key, "2026-12-13")
        first = await memory.refresh_profile(key, automatic=True)
        assert first["status"] == "generated"
        await _record(memory, key, "2026-12-14")
        assert (await memory.refresh_profile(key, automatic=True))["status"] == "cached"
        recall = await memory.read("elsewhere", profile_key=key)
        assert recall["profile"]["generated"] == {"department": {"value": "dental", "observations": 32}}
        assert len(calls) == 1

    asyncio.run(exercise())


def test_background_keeps_valid_profile_when_history_changes_but_model_input_does_not():
    async def exercise():
        refreshing, release = asyncio.Event(), asyncio.Event()

        async def generate(_):
            refreshing.set()
            await release.wait()
            return SimpleNamespace(content=[{"type": "text", "text": '{"department":"dental"}'}],
                                   stop_reason="end_turn")

        memory = HospitalMemory(BackgroundRedis(), profile_generator=generate)
        key = await memory.create_account()
        await _record(memory, key, *["2026-12-12"] * 32)
        refresh = asyncio.create_task(memory.refresh_profile(key, automatic=True))
        await asyncio.wait_for(refreshing.wait(), 1)
        await _record(memory, key, "2026-12-13")
        release.set()
        generated = await refresh
        assert generated["status"] == "generated" and generated["model_calls"] == 1
        assert (await memory.refresh_profile(key, automatic=True))["status"] == "cached"

    asyncio.run(exercise())


def test_background_coalesces_jobs_is_bounded_and_only_observes_public_usage():
    async def exercise():
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        calls, events = [], []

        class Memory:
            async def refresh_profile(self, key, *, automatic):
                assert automatic
                calls.append(key)
                if key == "first":
                    started.set()
                    await release.wait()
                    return {"model_calls": 1, "status": "generated", "stop_reason": "end_turn",
                            "usage": {"output_tokens": 9}, "profile": {"private": "not monitored"}}
                finished.set()
                return {"model_calls": 0, "status": "unchanged"}

        background = HospitalProfileBackground(Memory(), observe=events.append, queue_limit=2,
                                               debounce=0, min_interval=0)
        assert background.schedule("first")
        assert not background.schedule("first")
        await asyncio.wait_for(started.wait(), 1)
        assert background.schedule("second")
        assert not background.schedule("second")
        assert background.schedule("third")
        assert not background.schedule("queue-is-full")
        release.set()
        await asyncio.wait_for(finished.wait(), 1)
        await background.aclose()
        assert events == [{"model_calls": 1, "status": "generated", "stop_reason": "end_turn",
                           "usage": {"output_tokens": 9}}]
        assert calls[:2] == ["first", "second"]
        assert not background.schedule("already-closed")

    asyncio.run(exercise())


def test_background_respects_disabled_and_monitor_degraded_modes_and_can_close_during_debounce():
    async def exercise():
        calls = []

        class Memory:
            async def refresh_profile(self, *args, **_kwargs):
                calls.append(args)
                return {"model_calls": 1, "status": "generated"}

        disabled = HospitalProfileBackground(Memory(), enabled=False)
        assert not disabled.schedule("opted-in")
        await disabled.aclose()
        degraded = HospitalProfileBackground(Memory(), debounce=0)
        degraded.model_available = lambda: False
        degraded.schedule("opted-in")
        await asyncio.sleep(0)
        await degraded.aclose()
        waiting = HospitalProfileBackground(Memory(), debounce=30)
        waiting.schedule("opted-in")
        await asyncio.sleep(0)
        await asyncio.wait_for(waiting.aclose(), 1)
        assert not calls

    asyncio.run(exercise())

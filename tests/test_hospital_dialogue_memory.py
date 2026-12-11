import asyncio

from memory.hospital_memory import HospitalHistoryIndex, HospitalMemory, _parse_summary, _profile_patterns
from test_hospital_memory import MemoryRedis


def test_dialogue_recall_keeps_safe_topics_and_isolates_revoked_memory(tmp_path):
    redis = MemoryRedis()
    index = HospitalHistoryIndex.open(path=tmp_path)
    memory = HospitalMemory(redis, history_index=index)

    async def exercise():
        profile_key = await memory.create_account()
        other_key = await memory.create_account()
        question = "西院区牙科怎么退号？我的凭据是 RAW_PRIVATE 2026-12-13"
        assert await memory.record_dialogue("original", question=question, intent="cancel", profile_key=profile_key)
        assert await memory.record_dialogue("original", question="东院区眼科初诊须知", intent="visit",
                                            profile_key=profile_key)
        recalled = await memory.read("new", intent="cancel", query="牙医退号规则", profile_key=profile_key)
        assert recalled["recall_backend"] == "chromadb"
        assert recalled["summaries"][0] == {
            "intent": "cancel", "context": {"campus": "west", "department": "dental"}, "actions": ["discuss_guide"],
        }
        assert not recalled["profile"]["favorites"]
        assert not recalled["profile"]["recent_actions"]
        assert not (await memory.read("new", action="cancel_booking", profile_key=profile_key))["summaries"]
        assert not (await memory.read("new", action="search_slots", profile_key=profile_key))["summaries"]
        assert not (await memory.read("new"))["summaries"]
        assert not (await memory.read("new", profile_key=other_key))["summaries"]
        assert not any(secret in str(redis.lists) for secret in (question, "RAW_PRIVATE", "2026-12-13", profile_key))
        assert not any(secret in str(index._collection.get(include=["documents", "metadatas"]))
                       for secret in (question, "RAW_PRIVATE", "2026-12-13", profile_key))
        await memory.clear_profile(profile_key)
        assert not await memory.record_dialogue("original", question=question, intent="cancel", profile_key=profile_key)
        assert not (await memory.read("new", profile_key=profile_key))["summaries"]

    asyncio.run(exercise())


def test_only_unambiguous_stated_preferences_inform_dialogue_profile():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)

    async def exercise():
        profile = await memory.create_account()
        for question in ("我一般会选西院区口腔科，怎么初诊", "我更喜欢西院区牙科，初诊要带什么"):
            assert await memory.record_dialogue("one", question=question, intent="visit", profile_key=profile)
        for question in ("东院区眼科怎么退号", "东院区眼科取消预约怎么办",
                         "我喜欢东院区眼科还是西院区口腔科，怎么退号",
                         "我喜欢住在东院区附近的朋友，怎么退号",
                         "初诊准备什么，我不想去东院区眼科"):
            intent = "visit" if "初诊" in question else "cancel"
            assert await memory.record_dialogue("one", question=question, intent=intent, profile_key=profile)
        for question, intent in (("我有症状，要挂什么科", "navigation"), ("东院心情很好", "navigation"),
                                 ("别取消预约", "cancel"), ("先前查口腔科是哪天？", "availability")):
            assert not await memory.record_dialogue("one", question=question, intent=intent, profile_key=profile)
        stored = await memory.read("new", profile_key=profile)
        assert stored["profile"]["favorites"] == {"campus": "west", "department": "dental"}
        assert stored["profile"]["favorite_counts"] == {"campus": 2, "department": 2}
        _, history = memory._profile_keys(profile)
        patterns = _profile_patterns([_parse_summary(row) for row in redis.lrange(history, 0, 31)])
        assert patterns["department"] == {"dental": 2}
        assert (await memory.read("new", profile_key=profile, action="confirm_booking"))["summaries"] == []

    asyncio.run(exercise())


def test_record_reports_whether_opted_in_shared_append_happened():
    redis = MemoryRedis()
    memory = HospitalMemory(redis)

    async def exercise():
        profile_key = "1" * 64
        fields = {"campus": "west", "department": "eye"}
        assert not await memory.record("one", intent="availability", context=fields, tools=("search_slots",),
                                       profile_key=profile_key)
        await memory.enable_profile(profile_key)
        assert await memory.record("one", intent="availability", context=fields, tools=("search_slots",),
                                   profile_key=profile_key)
        assert not await memory.record("one", intent="booking", context=fields, tools=("select_slot",),
                                       profile_key=profile_key)

    asyncio.run(exercise())

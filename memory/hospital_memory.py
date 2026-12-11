"""Structured memory for simulated booking sessions and opt-in recall."""

import json
import re
from collections import Counter
from datetime import date
from hashlib import sha256
from secrets import token_hex

from workflows.hospital_booking import CAMPUSES, DEPARTMENTS
from workflows.hospital_navigation import HospitalGuideEmbedding


_PREFERENCE_VALUES = {"campus": CAMPUSES, "department": DEPARTMENTS}
_INTENTS = {
    "navigation": "院区 门诊 导航", "availability": "查号 号源 余量 有号 还有位",
    "booking": "挂号 预约", "cancel": "取消预约 退号 撤销",
    "reschedule": "改期 改约 换时段", "visit": "就诊 报到 初诊",
}
_ACTIONS = {
    "update_context": "更新查号条件", "search_slots": "查询号源", "search_alternative_slots": "其他院区 备选号源",
    "select_slot": "选择时段", "confirm_booking": "确认预约", "reschedule_booking": "改期预约",
    "cancel_booking": "取消预约",
}
_HISTORY_QUERY = re.compile(
    r"(?:请问)?(?:我)?(?:上次|之前|先前)"
    r"(?:查了什么|查过什么|选的是什么|查号条件是什么|"
    r"(?:查询|查过|查)(?P<topic>[^，,。！？?!；;]{1,32}?)"
    r"(?:的就诊日期是哪天|是什么日期|是哪天|是哪个院区|在哪个院区|的条件是什么|是什么条件))"
    r"[？?。]?"
)
_DATE_MENTION = re.compile(r"(?<![0-9])\d{4}-\d{2}-\d{2}(?![0-9])")
_HISTORY_FIELDS = {
    "campus": {value: (label, label.removesuffix("区")) for value, label in CAMPUSES.items()},
    "department": {value: (label,) for value, label in DEPARTMENTS.items()},
}
_HISTORY_FILLERS = re.compile(r"查询条件|就诊|日期|号源|余量|时段|挂号|预约|(?:的|和|与|在|\s)+")
_EMBEDDING = HospitalGuideEmbedding()
_HISTORY_LIMIT = 32
_RECALL_LIMIT = 6
_TTL = 30 * 24 * 60 * 60
_PROFILE_TOKEN = re.compile(r"[0-9a-f]{64}")
_ACCOUNT_TOKEN = re.compile(r"em_[0-9a-f]{64}")
_APPEND_PROFILE = """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
redis.call('LPUSH', KEYS[2], ARGV[1])
redis.call('LTRIM', KEYS[2], 0, tonumber(ARGV[2]) - 1)
redis.call('EXPIRE', KEYS[2], ARGV[3])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 1
"""


def _known_preferences(values):
    return {
        field: value for field, choices in _PREFERENCE_VALUES.items()
        if isinstance(value := values.get(field), str) and value in choices
    }


def _iso_date(value):
    if isinstance(value, str):
        try:
            if date.fromisoformat(value).isoformat() == value:
                return value
        except ValueError:
            pass
    return None


def _summary(intent, context, actions):
    if not isinstance(intent, str) or intent not in _INTENTS:
        raise ValueError("Unrecognized simulated hospital intent.")
    fields = _known_preferences(context)
    if day := _iso_date(context.get("date")):
        fields["date"] = day
    safe_actions = [action for action in actions if isinstance(action, str) and action in _ACTIONS]
    return {"intent": intent, "context": fields, "actions": list(dict.fromkeys(safe_actions))}


def _preferences_from_redis(values):
    return _known_preferences({
        key.decode("utf-8") if isinstance(key, bytes) else key:
        value.decode("utf-8") if isinstance(value, bytes) else value
        for key, value in values.items()
    })


def _parse_summary(raw):
    item = json.loads(raw)
    if (not isinstance(item, dict) or not isinstance(item.get("context"), dict)
            or not isinstance(item.get("actions"), list)):
        raise ValueError("Malformed simulated hospital summary.")
    return _summary(item.get("intent"), item["context"], item["actions"])


def _profile_view(active, summaries):
    favorites = {}
    favorite_counts = {}
    for field in _PREFERENCE_VALUES:
        counts = Counter(item["context"][field] for item in summaries if field in item["context"])
        if counts:
            value, count = counts.most_common(1)[0]
            favorites[field] = value
            favorite_counts[field] = count
    return {"active": active, "favorites": favorites, "favorite_counts": favorite_counts,
            "summary_count": len(summaries)}


def historical_search_query(message):
    return _HISTORY_QUERY.fullmatch(message) is not None


def _mentioned_context(query):
    match = _HISTORY_QUERY.fullmatch(query)
    topic = (match.group("topic") or "") if match else query
    fields = {
        field: {value for value, labels in names.items() if any(label in topic for label in labels)}
        for field, names in _HISTORY_FIELDS.items()
    }
    dates = _DATE_MENTION.findall(topic)
    fields["date"] = {value for day in dates if (value := _iso_date(day))}
    variants = sorted({label for names in _HISTORY_FIELDS.values() for labels in names.values() for label in labels},
                      key=len, reverse=True)
    for label in (*variants, *fields["date"]):
        topic = topic.replace(label, "")
    if match and _HISTORY_FILLERS.sub("", topic):
        return None
    return {field: values for field, values in fields.items() if values}


def _semantic_rank(summaries, query, intent):
    texts = []
    for summary in summaries:
        context = summary["context"]
        labels = [names[context[field]] for field, names in _PREFERENCE_VALUES.items() if field in context]
        texts.append(" ".join([_INTENTS[summary["intent"]], *labels, context.get("date", ""),
                               *(_ACTIONS[action] for action in summary["actions"])]))
    query_vector, *vectors = _EMBEDDING([query, *texts])
    scores = [float(query_vector @ candidate) for candidate in vectors]
    if max(scores, default=0.0) < 0.05:
        return None
    ranked = sorted(zip(summaries, scores), key=lambda pair: (intent is not None and pair[0]["intent"] != intent,
                                                               -pair[1]))
    return [summary for summary, _ in ranked]


class HospitalMemory:
    """Recall safe facts within one session and from an explicitly enabled browser profile."""

    def __init__(self, redis):
        self._redis = redis

    @staticmethod
    def _keys(session_id):
        prefix = f"echomind:hospital-demo:v1:memory:{session_id}"
        return f"{prefix}:summary", f"{prefix}:preferences"

    @staticmethod
    def _profile_keys(profile_key):
        if not isinstance(profile_key, str) or not (
            _PROFILE_TOKEN.fullmatch(profile_key) or _ACCOUNT_TOKEN.fullmatch(profile_key)
        ):
            raise ValueError("Invalid memory key.")
        digest = sha256(profile_key.encode("ascii")).hexdigest()
        kind = "account" if profile_key.startswith("em_") else "browser"
        prefix = f"echomind:hospital-demo:v1:{kind}-memory:{digest}"
        return f"{prefix}:enabled", f"{prefix}:summary"

    async def enable_profile(self, profile_key):
        if not _PROFILE_TOKEN.fullmatch(profile_key):
            raise ValueError("Invalid browser memory key.")
        active_key, _ = self._profile_keys(profile_key)
        await self._redis.set(active_key, "1", ex=_TTL, nx=True)

    async def create_account(self):
        key = "em_" + token_hex(32)
        active_key, _ = self._profile_keys(key)
        if not await self._redis.set(active_key, "1", ex=_TTL, nx=True):
            raise RuntimeError("Could not allocate demo account.")
        return key

    async def account_active(self, key):
        if not _ACCOUNT_TOKEN.fullmatch(key):
            return False
        active, _ = self._profile_keys(key)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.exists(active)
            exists, = await pipe.execute()
        return bool(exists)

    async def clear_profile(self, profile_key):
        await self._redis.delete(*self._profile_keys(profile_key))

    async def read(self, session_id, *, intent=None, action=None, query="", match_context=False, profile_key=None):
        summary_key, preferences_key = self._keys(session_id)
        profile_keys = self._profile_keys(profile_key) if profile_key is not None else None
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lrange(summary_key, 0, _HISTORY_LIMIT - 1)
            pipe.hgetall(preferences_key)
            if profile_keys:
                pipe.exists(profile_keys[0])
                pipe.lrange(profile_keys[1], 0, _HISTORY_LIMIT - 1)
            stored, preferences, *browser = await pipe.execute()

        summaries = []
        active = bool(browser and browser[0])
        shared = [_parse_summary(raw) for raw in browser[1]] if active else []
        session = [_parse_summary(raw) for raw in stored]
        candidates = [*shared, *session] if match_context else [*session, *shared]
        for summary in candidates:
            if (action is None or action in summary["actions"]) and summary not in summaries:
                summaries.append(summary)
        if intent is not None:
            summaries.sort(key=lambda item: item["intent"] != intent)
        recall = "recent"
        if query and match_context:
            fields = _mentioned_context(query)
            if fields is None:
                summaries = []
                recall = "filtered"
            elif fields:
                summaries = [item for item in summaries
                             if all({item["context"].get(field)} == values for field, values in fields.items())]
                recall = "filtered"
        elif query and summaries:
            ranked = _semantic_rank(summaries, query, intent)
            if ranked:
                summaries = ranked
                recall = "semantic"
        result = {"summaries": summaries[:_RECALL_LIMIT], "preferences": _preferences_from_redis(preferences)}
        if profile_keys:
            result["profile"] = _profile_view(active, shared)
            if profile_key.startswith("em_"):
                result["profile"]["kind"] = "account"
                result["profile"]["recent_actions"] = dict(Counter(
                    item["intent"] for item in shared if item["intent"] in _INTENTS
                ))
        if query:
            result["recall"] = recall
        return result

    async def record(self, session_id, *, intent, context, tools=(), profile_key=None):
        """Save only validated administrative operations and conditions."""
        summary_key, _ = self._keys(session_id)
        payload = _summary(intent, context, tools)
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        profile_keys = self._profile_keys(profile_key) if profile_key is not None else None
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lpush(summary_key, encoded)
            pipe.ltrim(summary_key, 0, _HISTORY_LIMIT - 1)
            pipe.expire(summary_key, _TTL)
            share = (intent == "availability" and "search_slots" in payload["actions"]) or (
                bool(profile_key and profile_key.startswith("em_"))
                and any(action in {"confirm_booking", "reschedule_booking", "cancel_booking"}
                        for action in payload["actions"])
            )
            if profile_keys and share:
                # A concurrent clear removes the marker before any later write can recreate the profile.
                pipe.eval(_APPEND_PROFILE, 2, *profile_keys, encoded, _HISTORY_LIMIT, _TTL)
            await pipe.execute()

    async def set_preferences(self, session_id, preferences):
        """Update supplied fields atomically; explicit null removes a field."""
        for field, value in preferences.items():
            if field not in _PREFERENCE_VALUES or (value is not None and (
                not isinstance(value, str) or value not in _PREFERENCE_VALUES[field]
            )):
                raise ValueError("Only known simulated campuses and departments can be saved.")
        _, preferences_key = self._keys(session_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            for field, value in preferences.items():
                if value is None:
                    pipe.hdel(preferences_key, field)
                else:
                    pipe.hset(preferences_key, field, value)
            if preferences:
                pipe.expire(preferences_key, _TTL)
            pipe.hgetall(preferences_key)
            *_, profile = await pipe.execute()
        return _preferences_from_redis(profile)

    async def clear(self, session_id, recent_key=None):
        keys = self._keys(session_id)
        if recent_key is not None:
            keys += (recent_key,)
        await self._redis.delete(*keys)

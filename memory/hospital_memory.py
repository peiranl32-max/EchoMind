"""Structured memory for simulated booking sessions and opt-in recall."""

import asyncio
import json
import logging
import re
from collections import Counter
from datetime import date
from hashlib import sha256
from secrets import token_hex

from workflows.hospital_booking import CAMPUSES, DEPARTMENTS
from workflows.hospital_navigation import HospitalGuideEmbedding


logger = logging.getLogger(__name__)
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
_SEMANTIC_HISTORY_QUERY = re.compile(
    r"(?:请问)?(?:我)?(?:上回|那次|上一回|以前|上次|之前|先前)"
    r"(?:找过|搜过|查过|查的|查|看过|问过)(?P<topic>[^，,。！？?!；;]{1,32}?)"
    r"[，, ]?(?:当时|那次)?(?:的就诊日期|的日期|的就诊院区|的院区)?"
    r"(?:是哪天|在哪天|是什么时候|是什么日期|几号|是哪个院区|在哪个院区|是什么条件)[？?。]?"
)
_DATE_MENTION = re.compile(r"(?<![0-9])\d{4}-\d{2}-\d{2}(?![0-9])")
_HISTORY_FIELDS = {
    "campus": {value: (label, label.removesuffix("区")) for value, label in CAMPUSES.items()},
    "department": {value: (label,) for value, label in DEPARTMENTS.items()},
}
_HISTORY_FIELDS["department"]["dental"] += ("牙科", "牙医")
_HISTORY_FIELDS["department"]["eye"] += ("眼睛科",)
_HISTORY_FILLERS = re.compile(r"查询条件|就诊|日期|号源|余量|时段|挂号|预约|(?:的|和|与|在|\s)+")
_EMBEDDING = HospitalGuideEmbedding()
_HISTORY_LIMIT = 32
_RECALL_LIMIT = 6
_TTL = 30 * 24 * 60 * 60
_PROFILE_TOKEN = re.compile(r"[0-9a-f]{64}")
_ACCOUNT_TOKEN = re.compile(r"em_[0-9a-f]{64}")
_PROFILE_LOCK_TTL = 30
_APPEND_PROFILE = """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
redis.call('LPUSH', KEYS[2], ARGV[1])
redis.call('LTRIM', KEYS[2], 0, tonumber(ARGV[2]) - 1)
redis.call('EXPIRE', KEYS[2], ARGV[3])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 1
"""
_SAVE_GENERATED_PROFILE = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] or redis.call('GET', KEYS[3]) ~= ARGV[2] then
    return 0
end
local items = redis.call('LRANGE', KEYS[2], 0, -1)
if #items ~= #ARGV - 4 then return 0 end
for i = 1, #items do
    if items[i] ~= ARGV[i + 4] then return 0 end
end
redis.call('SET', KEYS[4], ARGV[3], 'EX', ARGV[4])
return 1
"""
_REMOVE_PROFILE_LOCK = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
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
    return _HISTORY_QUERY.fullmatch(message) is not None or _SEMANTIC_HISTORY_QUERY.fullmatch(message) is not None


def _mentioned_context(query):
    match = _HISTORY_QUERY.fullmatch(query) or _SEMANTIC_HISTORY_QUERY.fullmatch(query)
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


def _summary_text(summary, *, include_date=False):
    context = summary["context"]
    labels = [names[context[field]] for field, names in _PREFERENCE_VALUES.items() if field in context]
    if include_date and context.get("date"):
        labels.append(context["date"])
    labels.extend(_ACTIONS[action] for action in sorted(summary["actions"]))
    return " ".join([_INTENTS[summary["intent"]], *labels])


def _rank(summaries, scores, intent):
    if max(scores, default=0.0) < 0.05:
        return None
    ranked = sorted(zip(summaries, scores), key=lambda pair: (intent is not None and pair[0]["intent"] != intent,
                                                               -pair[1]))
    return [summary for summary, _ in ranked]


def _semantic_rank(summaries, query, intent):
    texts = [_summary_text(summary, include_date=True) for summary in summaries]
    query_vector, *vectors = _EMBEDDING([query, *texts])
    return _rank(summaries, [float(query_vector @ candidate) for candidate in vectors], intent)


def _index_query(query):
    keywords = {term for label in (*_INTENTS.values(), *_ACTIONS.values()) for term in label.split()}
    terms = {term for term in keywords if term in query}
    for names in _HISTORY_FIELDS.values():
        terms.update(labels[0] for labels in names.values() if any(label in query for label in labels))
    return " ".join(sorted(terms))


class HospitalHistoryIndex:
    """Rank Redis-authorized episodes using reusable, non-user-specific Chroma vectors."""

    _COLLECTION = "hospital_recall_v1"

    def __init__(self, collection):
        self._collection = collection

    @classmethod
    def open(cls, *, host=None, port=8000, path=None):
        import chromadb

        settings = chromadb.Settings(anonymized_telemetry=False)
        if host:
            client = chromadb.HttpClient(host=host, port=port, settings=settings)
        elif path is not None:
            client = chromadb.PersistentClient(path=str(path), settings=settings)
        else:
            raise ValueError("Provide a hospital Chroma host or local test path.")
        return cls(client.get_or_create_collection(cls._COLLECTION, embedding_function=None,
                                                   metadata={"hnsw:space": "cosine"}))

    def rank(self, summaries, query, intent):
        safe_query = _index_query(query)
        if not safe_query:
            return None
        texts = [_summary_text(summary) for summary in summaries]
        ids = [sha256(text.encode()).hexdigest() for text in texts]
        templates = dict(zip(ids, texts))
        stored = set(self._collection.get(ids=list(templates), include=[])["ids"])
        missing = {ident: text for ident, text in templates.items() if ident not in stored}
        if missing:
            self._collection.upsert(
                ids=list(missing), metadatas=[{"template": ident} for ident in missing],
                embeddings=[vector.tolist() for vector in _EMBEDDING(list(missing.values()))],
            )
        vector, = _EMBEDDING([safe_query])
        result = self._collection.query(query_embeddings=[vector.tolist()], n_results=len(templates),
                                        where={"template": {"$in": list(templates)}}, include=["distances"])
        scores = {ident: 1.0 - distance for ident, distance in zip(result["ids"][0], result["distances"][0])}
        return _rank(summaries, [scores.get(ident, 0.0) for ident in ids], intent)


def _profile_patterns(summaries):
    counts = {field: Counter(item["context"][field] for item in summaries if field in item["context"])
              for field in _PREFERENCE_VALUES}
    counts["intent"] = Counter(item["intent"] for item in summaries)
    return {field: dict(values) for field, values in counts.items() if max(values.values(), default=0) >= 2}


def _validated_profile(raw, patterns):
    def unique_object(pairs):
        item = dict(pairs)
        if len(item) != len(pairs):
            raise ValueError("Duplicate memory profile fields.")
        return item

    item = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(item, dict) or not item or set(item) - patterns.keys():
        raise ValueError("Invalid memory profile fields.")
    result = {}
    for field, choice in item.items():
        counts = patterns[field]
        if not isinstance(choice, str) or counts.get(choice) != max(counts.values()):
            raise ValueError("Memory profile preference lacks sufficient evidence.")
        result[field] = {"value": choice, "observations": counts[choice]}
    return result


def _profile_revision(rows):
    encoded = [item.decode("utf-8") if isinstance(item, bytes) else item for item in rows]
    return sha256(json.dumps(encoded, ensure_ascii=False).encode()).hexdigest()


def _read_generated(raw, rows, patterns):
    if not raw:
        return None
    try:
        cached = json.loads(raw)
        if not isinstance(cached, dict) or cached.get("revision") != _profile_revision(rows):
            return None
        return _validated_profile(cached.get("content"), patterns)
    except (TypeError, ValueError):
        return None


def memory_profile_generator(client, model):
    """Use the shared LangChain transport with no tools and one bounded SDK request."""
    if client is None:
        return None
    from core.langchain_backend import LangChainAgentBackend

    transport = LangChainAgentBackend(client)

    async def generate(patterns):
        return await transport.create(
            system=("根据模拟挂号的已验证行政记录计数，提取常用条件。只输出一个 JSON 对象。"
                    "键限于提供的 campus、department、intent，可略去；"
                    "值须是该键计数最高且至少出现两次的枚举。不要输出解释、个人或医疗信息。"),
            messages=[{"role": "user", "content": json.dumps(patterns, ensure_ascii=False)}],
            model=model, max_tokens=96, temperature=0, extra_body={"thinking": {"type": "disabled"}},
        )

    return generate


class HospitalMemory:
    """Recall safe facts within one session and from an explicitly enabled browser profile."""

    def __init__(self, redis, *, history_index=None, profile_generator=None):
        self._redis = redis
        self._history_index = history_index
        self._profile_generator = profile_generator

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

    @classmethod
    def _generated_keys(cls, profile_key):
        marker, history = cls._profile_keys(profile_key)
        return marker, history, marker + ":refresh", marker + ":generated"

    async def enable_profile(self, profile_key):
        if not _PROFILE_TOKEN.fullmatch(profile_key):
            raise ValueError("Invalid browser memory key.")
        active_key, _ = self._profile_keys(profile_key)
        await self._redis.set(active_key, token_hex(16), ex=_TTL, nx=True)

    async def create_account(self):
        key = "em_" + token_hex(32)
        active_key, _ = self._profile_keys(key)
        if not await self._redis.set(active_key, token_hex(16), ex=_TTL, nx=True):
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
        await self._redis.delete(*self._generated_keys(profile_key))

    async def refresh_profile(self, profile_key):
        marker_key, history_key, lock_key, generated_key = self._generated_keys(profile_key)
        answer = {"model_calls": 0}
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.get(marker_key)
            pipe.lrange(history_key, 0, _HISTORY_LIMIT - 1)
            pipe.get(generated_key)
            marker, rows, cached = await pipe.execute()
        if not marker:
            return {**answer, "status": "inactive"}
        summaries = [_parse_summary(raw) for raw in rows]
        statistics = _profile_view(True, summaries)
        patterns = _profile_patterns(summaries)
        if not patterns:
            return {**answer, "status": "empty", "profile": statistics}
        if generated := _read_generated(cached, rows, patterns):
            return {**answer, "status": "cached", "profile": {**statistics, "generated": generated}}
        if self._profile_generator is None:
            return {**answer, "status": "local", "profile": statistics}

        lock = token_hex(16)
        if not await self._redis.set(lock_key, lock, ex=_PROFILE_LOCK_TTL, nx=True):
            return {**answer, "status": "busy"}
        try:
            # Recheck after acquiring the lock so concurrent refreshes cannot spend twice on the same revision.
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.get(marker_key)
                pipe.lrange(history_key, 0, _HISTORY_LIMIT - 1)
                pipe.get(generated_key)
                current_marker, current_rows, cached = await pipe.execute()
            if current_marker != marker or current_rows != rows:
                return {**answer, "status": "changed"}
            if generated := _read_generated(cached, rows, patterns):
                return {**answer, "status": "cached", "profile": {**statistics, "generated": generated}}
            answer["model_calls"] = 1
            try:
                response = await self._profile_generator(patterns)
            except Exception as exc:
                logger.warning("Hospital memory profile unavailable (%s)", type(exc).__name__)
                return {**answer, "status": "unavailable", "profile": statistics}
            answer["stop_reason"] = response.stop_reason
            if isinstance(response.usage, dict):
                answer["usage"] = {field: response.usage[field] for field in ("input_tokens", "output_tokens")
                                   if type(response.usage.get(field)) is int}
            if response.stop_reason != "end_turn":
                return {**answer, "status": "invalid", "profile": statistics}
            content = response.content
            if (not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict)
                    or content[0].get("type") != "text" or not isinstance(raw := content[0].get("text"), str)
                    or len(raw) > 250):
                return {**answer, "status": "invalid", "profile": statistics}
            try:
                generated = _validated_profile(raw, patterns)
            except (ValueError, TypeError):
                return {**answer, "status": "invalid", "profile": statistics}
            canonical = json.dumps({field: item["value"] for field, item in generated.items()})
            record = json.dumps({"revision": _profile_revision(rows), "content": canonical})
            saved = await self._redis.eval(
                _SAVE_GENERATED_PROFILE, 4, marker_key, history_key, lock_key, generated_key,
                marker, lock, record, _TTL, *rows,
            )
            if not saved:
                return {**answer, "status": "changed"}
            return {**answer, "status": "generated", "profile": {**statistics, "generated": generated}}
        finally:
            await self._redis.eval(_REMOVE_PROFILE_LOCK, 1, lock_key, lock)

    async def read(self, session_id, *, intent=None, action=None, query="", match_context=False, profile_key=None):
        summary_key, preferences_key = self._keys(session_id)
        profile_keys = self._generated_keys(profile_key) if profile_key is not None else None
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lrange(summary_key, 0, _HISTORY_LIMIT - 1)
            pipe.hgetall(preferences_key)
            if profile_keys:
                pipe.exists(profile_keys[0])
                pipe.lrange(profile_keys[1], 0, _HISTORY_LIMIT - 1)
                pipe.get(profile_keys[3])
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
        recall, recall_backend = "recent", None
        if query and match_context:
            fields = _mentioned_context(query)
            if fields is None:
                summaries = []
                recall = "filtered"
            elif fields:
                summaries = [item for item in summaries
                             if all({item["context"].get(field)} == values for field, values in fields.items())]
                recall = "filtered"
        paraphrase = bool(match_context and _HISTORY_QUERY.fullmatch(query) is None
                          and _SEMANTIC_HISTORY_QUERY.fullmatch(query))
        if query and summaries and (not match_context or paraphrase):
            ranked = None
            if self._history_index is not None:
                try:
                    ranked = await asyncio.to_thread(self._history_index.rank, summaries, query, intent)
                    if ranked:
                        recall_backend = "chromadb"
                except Exception as exc:
                    logger.warning("Hospital history index unavailable (%s)", type(exc).__name__)
            if ranked is None:
                ranked = _semantic_rank(summaries, _index_query(query) if paraphrase else query, intent)
                if ranked:
                    recall_backend = "local"
            if ranked:
                summaries = ranked
                recall = "semantic"
        result = {"summaries": summaries[:_RECALL_LIMIT], "preferences": _preferences_from_redis(preferences)}
        if profile_keys:
            result["profile"] = _profile_view(active, shared)
            if active:
                if generated := _read_generated(browser[2], browser[1], _profile_patterns(shared)):
                    result["profile"]["generated"] = generated
            if profile_key.startswith("em_"):
                result["profile"]["kind"] = "account"
                result["profile"]["recent_actions"] = dict(Counter(
                    item["intent"] for item in shared if item["intent"] in _INTENTS
                ))
        if query:
            result["recall"] = recall
            if recall_backend is not None:
                result["recall_backend"] = recall_backend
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

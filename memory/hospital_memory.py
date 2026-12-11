"""Longer-lived, structured memory for an anonymous simulated booking session."""

import json
from datetime import date

from workflows.hospital_booking import CAMPUSES, DEPARTMENTS


_PREFERENCE_VALUES = {"campus": CAMPUSES, "department": DEPARTMENTS}
_INTENTS = {"navigation", "availability", "booking", "cancel", "reschedule", "visit"}
_ACTIONS = {
    "update_context", "search_slots", "search_alternative_slots", "select_slot",
    "confirm_booking", "reschedule_booking", "cancel_booking",
}
_HISTORY_LIMIT = 32
_RECALL_LIMIT = 6
_TTL = 30 * 24 * 60 * 60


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


class HospitalMemory:
    """Recall safe facts within one session and remember only explicit preferences."""

    def __init__(self, redis):
        self._redis = redis

    @staticmethod
    def _keys(session_id):
        prefix = f"echomind:hospital-demo:v1:memory:{session_id}"
        return f"{prefix}:summary", f"{prefix}:preferences"

    async def read(self, session_id, *, intent=None, action=None):
        summary_key, preferences_key = self._keys(session_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lrange(summary_key, 0, _HISTORY_LIMIT - 1)
            pipe.hgetall(preferences_key)
            stored, profile = await pipe.execute()

        summaries = []
        for raw in stored:
            item = json.loads(raw)
            if (not isinstance(item, dict) or not isinstance(item.get("context"), dict)
                    or not isinstance(item.get("actions"), list)):
                raise ValueError("Malformed simulated hospital summary.")
            summary = _summary(item.get("intent"), item["context"], item["actions"])
            if (action is None or action in summary["actions"]) and summary not in summaries:
                summaries.append(summary)
        if intent is not None:
            summaries.sort(key=lambda item: item["intent"] != intent)
        return {"summaries": summaries[:_RECALL_LIMIT], "preferences": _preferences_from_redis(profile)}

    async def record(self, session_id, *, intent, context, tools=()):
        """Save only validated administrative operations and conditions."""
        summary_key, _ = self._keys(session_id)
        payload = _summary(intent, context, tools)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lpush(summary_key, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            pipe.ltrim(summary_key, 0, _HISTORY_LIMIT - 1)
            pipe.expire(summary_key, _TTL)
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

"""Fixed-origin DeepSeek transport for the optional official τ² experiment."""
import hashlib
import http.client
import json
import time
from collections import Counter
from contextvars import ContextVar

from echorail.providers import REMOTE_MODEL, _secret

CURRENT = ContextVar("tau2_meter")


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class TransportError(Exception):
    pass


def post(payload):
    conn = http.client.HTTPSConnection("api.deepseek.com", timeout=65)
    try:
        conn.request("POST", "/chat/completions", json.dumps(payload).encode(),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + _secret()})
        resp = conn.getresponse()
        if resp.status != 200:
            raise TransportError(f"http_{resp.status}")
        data = json.loads(resp.read(1024 * 1024))
        if data.get("model") != REMOTE_MODEL:
            raise TransportError("model_mismatch")
        return {"model": data["model"], "choices": data["choices"],
                "usage": {k: data["usage"][k] for k in ("prompt_tokens", "completion_tokens")}}
    finally:
        conn.close()


class Meter:
    def __init__(self, directory, paid, prefix=None):
        self.directory = directory
        self.paid = paid
        self.prefix = prefix if paid else None
        self.usage = {role: Counter() for role in ("agent", "user", "judge")}
        self.sequence = 0

    def call(self, role, payload):
        self.sequence += 1
        if self.sequence > 64:
            raise TransportError("call_cap")
        path = self.directory / f"{self.sequence:03}.json"
        key = fingerprint(payload)
        counts = self.usage[role]
        if self.prefix is not None:
            try:
                candidate = json.loads((self.prefix / path.name).read_bytes())
                if candidate["hash"] != key or candidate["role"] != role or candidate["response"]["model"] != REMOTE_MODEL:
                    self.prefix = None
                elif not path.exists():
                    with path.open("x", encoding="utf-8") as f:
                        json.dump(candidate, f, ensure_ascii=False)
            except (FileNotFoundError, ValueError, KeyError):
                self.prefix = None
        if path.exists():
            saved = json.loads(path.read_text("utf-8"))
            if saved["hash"] != key or saved["role"] != role:
                raise TransportError("cache_mismatch")
            data = saved["response"]
        else:
            if not self.paid:
                raise TransportError("offline_cache_miss")
            for attempt in range(3):
                try:
                    counts["attempts"] += 1
                    data = post(payload)
                    break
                except TransportError as exc:
                    if str(exc) not in ("http_429", "http_500", "http_502", "http_503", "http_504") or attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            with path.open("x", encoding="utf-8") as f:
                json.dump({"hash": key, "role": role, "response": data}, f, ensure_ascii=False)
        counts.update(data["usage"])
        counts["responses"] += 1
        counts["truncated"] += int(data["choices"][0]["finish_reason"] == "length")
        return data


def completion(model, messages, tools=None, tool_choice=None, **kwargs):
    """Keep τ²'s message conversion, tool schemas, simulator and grading prompts."""
    from litellm import ModelResponse
    role = {"deepseek/agent": "agent", "deepseek/user": "user", "deepseek/judge": "judge"}[model]
    payload = dict(model=REMOTE_MODEL, messages=messages, temperature=0.0,
                   max_tokens=1536 if role == "judge" else 512, thinking={"type": "disabled"})
    if tools:
        payload.update(tools=tools, tool_choice=tool_choice or "auto")
    if role == "judge":
        payload["response_format"] = {"type": "json_object"}
    return ModelResponse(**CURRENT.get().call(role, payload))

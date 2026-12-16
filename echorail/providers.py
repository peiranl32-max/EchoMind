"""Single-request, no-retry JSON chat transports. Real calls require explicit host opt-in."""
import http.client
import json
import os
from pathlib import Path

from .journal import encode

LOCAL_MODEL = "qwen2.5-1.5b-instruct-q4_k_m"
REMOTE_MODEL = "deepseek-flash"
MAX_OUTPUT = 96


class ProviderError(Exception):
    """No HTTP bodies, request headers or exception messages in diagnostics."""


def _secret():
    path = os.environ.get("ECHOMIND_HOSPITAL_DEEPSEEK_SECRET_PATH")
    path = path or os.environ.get("ECHOMIND_HOSPITAL_DEEPSEEK_KEY_FILE")
    try:
        value = Path(path).read_text(encoding="utf-8-sig") if path else os.getenv("DEEPSEEK_API_KEY", "")
    except (OSError, UnicodeError):
        raise ProviderError("credential_unavailable") from None
    value = value.strip()
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise ProviderError("credential_unavailable")
    return value


class Chat:
    """A fixed loopback address or a fixed TLS origin. No client-provided URLs."""

    def __init__(self, provider, *, port=None, allow_paid=False, dev_seed=None):
        if dev_seed is not None and (provider != "qwen" or type(dev_seed) is not int or dev_seed not in (42, 73)):
            raise ValueError("Seeded sampling is restricted to the local development check")
        self.dev_seed = dev_seed
        if provider == "qwen" and type(port) is int and 0 < port < 65536:
            self.model = LOCAL_MODEL
        elif provider == "deepseek" and allow_paid is True and port is None:
            self.model = REMOTE_MODEL
        else:
            raise ValueError("Provide a loopback port for Qwen or explicitly enable DeepSeek")
        self.provider, self.port = provider, port

    def __call__(self, messages):
        payload = {"model": self.model, "messages": messages, "max_tokens": MAX_OUTPUT,
                   "temperature": 0.0, "response_format": {"type": "json_object"}}
        headers = {"Content-Type": "application/json"}
        if self.provider == "deepseek":
            headers["Authorization"] = "Bearer " + _secret()
            payload["thinking"] = {"type": "disabled"}
            conn = http.client.HTTPSConnection("api.deepseek.com", timeout=30)
            path = "/chat/completions"
        else:
            if self.dev_seed is not None:
                payload.update(seed=self.dev_seed, temperature=0.6)
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            path = "/v1/chat/completions"
        try:
            conn.request("POST", path, body=encode(payload).encode(), headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ProviderError(f"http_{response.status}")
            data = json.loads(response.read(256 * 1024))
            if not isinstance(data, dict) or data.get("model") != self.model:
                raise ProviderError("model_mismatch")
            # Only retain the action proposal and metering, never arbitrary server metadata.
            choices = []
            for choice in data["choices"]:
                message = choice["message"]
                if not isinstance(message, dict):
                    raise ProviderError("invalid_message")
                choices.append({"finish_reason": choice.get("finish_reason"),
                                "message": {k: message[k] for k in ("content", "refusal", "tool_calls", "function_call")
                                            if k in message}})
            usage = data.get("usage") or {}
            return {"model": self.model, "choices": choices,
                    "usage": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")}}
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError(type(exc).__name__) from None
        finally:
            conn.close()

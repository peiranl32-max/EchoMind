"""Strict bridge to EchoMind's Anthropic-compatible response shape.

Inject a synchronous function that owns client lifetime and request configuration.
No keys, automatic retries or provider clients are created here.
"""
from .contracts import Decision


def _get(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


class InvalidOutput(ValueError):
    def __init__(self, reason, usage):
        super().__init__(reason)
        self.reason, self.usage = reason, usage


def from_messages(send, decode_answer):
    """Exactly one native tool proposal or one domain-validated final text block."""
    def model(context):
        response = send(context)
        raw_usage = _get(response, "usage")
        usage = {k: _get(raw_usage, k) for k in ("input_tokens", "output_tokens")}
        if any(type(n) is not int or n < 0 for n in usage.values()):
            usage = {}
        stop = _get(response, "stop_reason")
        if stop == "max_tokens":
            raise InvalidOutput("max_tokens", usage)
        blocks = _get(response, "content")
        if isinstance(blocks, list) and len(blocks) == 1:
            block = blocks[0]
            if stop == "tool_use" and _get(block, "type") == "tool_use":
                return Decision(tool=_get(block, "name"), arguments=_get(block, "input"), **usage)
            if stop == "end_turn" and _get(block, "type") == "text":
                try:
                    answer = decode_answer(_get(block, "text"))
                    if isinstance(answer, dict):
                        return Decision(answer=answer, **usage)
                except (TypeError, ValueError):
                    pass
        raise InvalidOutput("invalid_protocol", usage)
    return model

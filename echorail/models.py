"""Strict bridges for Anthropic messages and JSON chat completions.

Inject a synchronous function that owns client lifetime and request configuration.
No keys, automatic retries or provider clients are created here.
"""
import json
from dataclasses import replace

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


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Ambiguous decision")
    return obj


def from_json_chat(send, decode):
    """One JSON decision per chat completion. Only the provider supplies usage.

    The application decoder validates evidence for terminal answers. Proposed
    tools and arguments still pass through the normal Runtime policy checks.
    """
    def model(context):
        response = send(context)
        raw = _get(response, "usage")
        usage = {"input_tokens": _get(raw, "prompt_tokens"), "output_tokens": _get(raw, "completion_tokens")}
        if any(type(n) is not int or n < 0 for n in usage.values()):
            usage = {}
        choices = _get(response, "choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise InvalidOutput("invalid_protocol", usage)
        stop = _get(choices[0], "finish_reason")
        if stop == "length":
            raise InvalidOutput("max_tokens", usage)
        message = _get(choices[0], "message")
        text = _get(message, "content")
        if (stop != "stop" or not isinstance(text, str) or _get(message, "tool_calls")
                or _get(message, "function_call") or _get(message, "refusal")):
            raise InvalidOutput("invalid_protocol", usage)
        try:
            proposal = json.loads(text, object_pairs_hook=_unique_fields, parse_constant=_invalid_number)
            if not isinstance(proposal, dict):
                raise ValueError
            decision = decode(proposal, context)
            if not isinstance(decision, Decision):
                raise ValueError
            decision.validate()
        except InvalidOutput as exc:
            raise InvalidOutput(exc.reason, usage) from None
        except (ValueError, TypeError, KeyError, RecursionError):
            raise InvalidOutput("invalid_protocol", usage) from None
        return replace(decision, input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
    return model


def _invalid_number(value):
    raise ValueError("Non-finite JSON number")

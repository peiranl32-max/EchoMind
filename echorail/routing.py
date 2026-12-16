"""Optional routing for isolated simulated tasks. No retries, fallback or remote defaults.

Use ONE router for the entire run, then pin the callable before entering Runtime:

    router = TaskRouter(port=8017, max_calls=64)
    chat = router.select(request=case["request"], fields=case["fields"])
    result = run_task(scenario, case, db, "constrained", chat=chat)

The budget and circuit breaker are in-process. The caller owns the router
lifetime. Already dispatched calls cannot be cancelled by a later failure.
"""
from dataclasses import dataclass, field
from threading import Lock
from typing import Callable

from .providers import Chat, ProviderError


@dataclass(frozen=True)
class PinnedChat:
    provider: str
    model: str
    reason: str
    _invoke: Callable = field(repr=False)

    def __call__(self, messages):
        return self._invoke(messages)


def _complexity(request, fields):
    """Fixed heuristics, independent of labels, hidden replies, and task identity."""
    if len(request.strip()) >= 80:
        return "long_request"
    visible = [value for value in fields.values() if value is not None]
    if len(visible) >= 6:
        return "many_fields"
    if any(isinstance(value, list) and len(value) >= 3 for value in visible):
        return "multiple_options"
    return "simple"


class TaskRouter:
    """Single-run shared ceilings count attempts, including transport failures.

    Complex tasks may use DeepSeek only with both allow_paid=True and a
    positive max_paid_calls. Selection reads no credentials or model output.
    """

    def __init__(self, *, port=8017, max_calls=8, allow_paid=False, max_paid_calls=0):
        if (type(max_calls) is not int or max_calls < 1 or type(max_paid_calls) is not int
                or not 0 <= max_paid_calls <= max_calls or type(allow_paid) is not bool
                or allow_paid != (max_paid_calls > 0)):
            raise ValueError("Set a positive total ceiling and explicitly opt in to a bounded paid subset")
        self._local = Chat("qwen", port=port)
        self._remote = Chat("deepseek", allow_paid=True) if allow_paid else None
        self._limit, self._paid_limit = max_calls, max_paid_calls
        self._calls = self._paid = 0
        self._stopped = False
        self._lock = Lock()

    def stats(self):
        with self._lock:
            return {"attempts": self._calls, "paid_attempts": self._paid, "stopped": self._stopped,
                    "max_calls": self._limit, "max_paid_calls": self._paid_limit}

    def _check(self, paid):
        if self._stopped:
            raise ProviderError("router_stopped")
        if self._calls >= self._limit:
            raise ProviderError("call_limit")
        if paid and self._paid >= self._paid_limit:
            raise ProviderError("paid_call_limit")

    def select(self, *, request: str, fields: dict) -> PinnedChat:
        """Pass only public task text and visible fields. This method never sends a request."""
        if not isinstance(request, str) or not isinstance(fields, dict):
            raise ValueError("Expected public request text and fields")
        reason = _complexity(request, fields)
        paid = self._remote is not None and reason != "simple"
        transport = self._remote if paid else self._local
        with self._lock:
            self._check(paid)

        def invoke(messages):
            with self._lock:
                self._check(paid)
                self._calls += 1
                self._paid += int(paid)
            try:
                return transport(messages)
            except Exception:
                with self._lock:
                    self._stopped = True
                raise ProviderError("router_transport_failure") from None

        return PinnedChat(transport.provider, transport.model,
                          reason if paid or reason == "simple" else "local_only", invoke)

"""Bounded background profile refresh for explicitly opted-in demo memory."""

import asyncio
import logging
from collections import OrderedDict
from time import monotonic


logger = logging.getLogger(__name__)


class HospitalProfileBackground:
    def __init__(self, memory, *, observe=None, enabled=True, queue_limit=32, debounce=1.0, min_interval=30.0):
        self._memory = memory
        self.observe = observe
        self.model_available = None
        self._enabled = enabled
        self._queue_limit = queue_limit
        self._debounce = debounce
        self._min_interval = min_interval
        self._pending = OrderedDict()
        self._worker = None
        self._closing = asyncio.Event()
        self._next_attempt = 0.0

    def schedule(self, profile_key):
        """Queue one refresh for an opted-in key without delaying its chat response."""
        if (not self._enabled or self._closing.is_set() or not profile_key
                or profile_key in self._pending or len(self._pending) >= self._queue_limit):
            return False
        self._pending[profile_key] = None
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())
        return True

    async def _run(self):
        delay = max(self._debounce, self._next_attempt - monotonic())
        try:
            while self._pending and not self._closing.is_set():
                if delay > 0:
                    try:
                        await asyncio.wait_for(self._closing.wait(), delay)
                    except TimeoutError:
                        pass
                if self._closing.is_set():
                    break
                profile_key, _ = self._pending.popitem(last=False)
                if self.model_available is None or self.model_available():
                    await self._refresh(profile_key)
                delay = self._next_attempt - monotonic()
        finally:
            self._worker = None

    async def _refresh(self, profile_key):
        try:
            report = await self._memory.refresh_profile(profile_key, automatic=True)
        except Exception as exc:
            self._next_attempt = monotonic() + self._min_interval
            logger.warning("Hospital background profile refresh unavailable (%s)", type(exc).__name__)
            return
        if not report.get("model_calls"):
            return
        self._next_attempt = monotonic() + self._min_interval
        if self.observe is not None:
            event = {field: report[field] for field in ("status", "model_calls", "stop_reason", "usage")
                     if field in report}
            try:
                self.observe(event)
            except Exception as exc:
                logger.warning("Hospital background profile observation failed (%s)", type(exc).__name__)

    async def aclose(self):
        """Discard waiting jobs and finish any already-started request before the SDK closes."""
        self._closing.set()
        self._pending.clear()
        if self._worker is not None:
            await self._worker

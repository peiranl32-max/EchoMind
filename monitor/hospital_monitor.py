"""Process-local hospital metrics, advisory routing feedback and alert delivery."""

import asyncio
import logging
from collections import Counter, OrderedDict, deque
from contextlib import asynccontextmanager, suppress
from threading import Lock
from time import monotonic

import httpx
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter as Metric, Histogram, generate_latest

from monitor.performance_monitor import PerformanceMonitor


logger = logging.getLogger(__name__)


class HospitalMonitor:
    def __init__(self, *, clock=monotonic):
        self._lock = Lock()
        self._counts = Counter()
        self._routes = Counter()
        self._statuses = Counter()
        self._duration_ms = 0.0
        self._clock = clock
        self._requests = Counter()
        self._recent_requests = deque(maxlen=30)
        self._provider_failures = 0
        self._provider_resume_at = 0.0
        self._role_samples = {role: deque(maxlen=15) for role in ("availability", "booking", "navigation")}
        self._role_pauses = {}
        self._webhook_outcomes = Counter()
        self._tool_history = OrderedDict()
        self._registry = CollectorRegistry()
        self._metrics = Metric("echomind_hospital_events", "Hospital workflow event totals", ["event"],
                               registry=self._registry)
        self._latency = Histogram("echomind_hospital_response_seconds", "Hospital response rendering duration",
                                  registry=self._registry)
        self._request_latency = Histogram("echomind_hospital_request_seconds", "Complete hospital HTTP request",
                                          ["method", "route"], registry=self._registry)
        self._request_count = Metric("echomind_hospital_requests", "Hospital HTTP request totals",
                                     ["method", "route", "code"], registry=self._registry)

    def record_request(self, method, route, code, duration_ms):
        method = method if method in {"GET", "POST", "PUT", "DELETE"} else "OTHER"
        with self._lock:
            self._requests[code] += 1
            self._recent_requests.append((code, duration_ms))
            self._request_latency.labels(method=method, route=route).observe(duration_ms / 1000)
            self._request_count.labels(method=method, route=route, code=code).inc()

    def model_available(self):
        with self._lock:
            return self._clock() >= self._provider_resume_at

    def role_model_allowed(self, role):
        with self._lock:
            return self._clock() >= self._role_pauses.get(role, 0)

    def routing_scores(self):
        with self._lock:
            return {
                role: max(0.5 if self._role_pauses.get(role, 0) > self._clock() else 0.0,
                          self._penalty(samples) if samples else 0.0)
                for role, samples in self._role_samples.items()
            }

    def remember_trace(self, session_key, request_id, trace):
        if not request_id:
            return
        fields = {
            "route": ("agent", "primary_agent", "supporting_agents", "actual_agents", "intent",
                      "orchestration_backend", "routing_reason", "routing_confidence",
                      "memory_summary_count", "memory_profile_fields"),
            "tool": ("agent", "name", "success", "latency_ms"),
            "retrieve": ("agent", "intent", "status", "backend", "source_ids", "query_count"),
            "protocol": ("status", "response_complete", "stop_reason"),
            "model": ("agent", "purpose", "status", "stop_reason", "model_calls", "duration_ms"),
            "handoff": ("status", "reason"),
            "harness": ("status", "steps", "tool_calls", "checks", "replayed"),
        }
        saved = [{"stage": item["stage"], **{
            key: item[key] for key in fields[item["stage"]] if key in item
        }} for item in trace if item["stage"] in fields]
        with self._lock:
            self._tool_history[(session_key, request_id)] = saved
            if len(self._tool_history) > 200:
                self._tool_history.popitem(last=False)

    def recent_traces(self, session_key, *, limit=20, request_id=None):
        with self._lock:
            if request_id is not None:
                trace = self._tool_history.get((session_key, request_id))
                return None if trace is None else {"request_id": request_id, "trace": trace}
            return [
                {"request_id": item_id, "trace": trace}
                for (owner, item_id), trace in reversed(self._tool_history.items()) if owner == session_key
            ][:limit]

    @staticmethod
    def _penalty(samples):
        return PerformanceMonitor._routing_penalty(
            sum(success for success, _ in samples) / len(samples),
            sum(ms for _, ms in samples) / len(samples),
        )

    def record(self, trace, duration_ms, *, chat_response=True):
        events = Counter(responses=1) if chat_response else Counter()
        routes, statuses = Counter(), Counter()
        model_outcomes = []
        degraded = False
        for item in trace:
            stage = item["stage"]
            status = item.get("status")
            if stage == "route":
                routes[item["agent"]] += 1
                for agent in item.get("supporting_agents", ()):
                    routes[agent] += 1
            if stage in ("intent", "model") and item.get("model_calls"):
                events["model_calls"] += item["model_calls"]
                if item.get("purpose") == "profile_background":
                    events["background_profile_model_calls"] += item["model_calls"]
                statuses[f"{stage}:{status}"] += 1
                events["input_tokens"] += item.get("usage", {}).get("input_tokens", 0)
                events["output_tokens"] += item.get("usage", {}).get("output_tokens", 0)
                if item.get("stop_reason") == "max_tokens":
                    events["truncated_model_calls"] += 1
                degraded |= status not in {"ok", "structured_valid", "success"}
                model_outcomes.append((status in {"ok", "structured_valid", "success"}, item.get("agent"),
                                       item.get("duration_ms")))
            if status == "monitor_fallback":
                events["monitor_fallback"] = 1
                degraded = True
            if stage in ("retrieve", "working_memory", "history_memory") and status == "unavailable":
                degraded = True
            if stage in ("protocol", "composer") and item.get("response_complete") is False:
                events["incomplete"] = 1
        if degraded:
            events["degraded"] = 1
        with self._lock:
            for success, role, latency in model_outcomes:
                if success:
                    self._provider_failures = 0
                else:
                    self._provider_failures += 1
                    if self._provider_failures >= 3:
                        self._provider_resume_at = self._clock() + 30
                        self._provider_failures = 0
                if role in self._role_samples and isinstance(latency, (float, int)) and latency >= 0:
                    samples = self._role_samples[role]
                    if self._clock() >= self._role_pauses.get(role, 0):
                        samples.append((success, latency))
                        if len(samples) >= 5 and self._penalty(samples) >= 0.5:
                            self._role_pauses[role] = self._clock() + 30
                            samples.clear()
            self._counts.update(events)
            self._routes.update(routes)
            self._statuses.update(statuses)
            if chat_response:
                self._duration_ms += duration_ms
                self._latency.observe(duration_ms / 1000)
            for event, count in events.items():
                self._metrics.labels(event=event).inc(count)

    def snapshot(self):
        with self._lock:
            counts = {key: self._counts[key] for key in (
                "responses", "model_calls", "input_tokens", "output_tokens",
                "truncated_model_calls", "incomplete", "degraded", "monitor_fallback", "background_profile_model_calls",
            )}
            mean_ms = self._duration_ms / counts["responses"] if counts["responses"] else 0.0
            recent = len(self._recent_requests)
            errors = sum(code >= 500 for code, _ in self._recent_requests)
            average_http_ms = sum(ms for _, ms in self._recent_requests) / recent if recent else 0.0
            alerts = []
            if recent >= 5 and errors / recent >= 0.2:
                alerts.append("high_http_5xx_rate")
            if recent >= 5 and average_http_ms >= 3000:
                alerts.append("high_request_latency")
            model_paused = self._clock() < self._provider_resume_at
            if model_paused:
                alerts.append("model_cooldown")
            paused_roles = sorted(role for role, until in self._role_pauses.items() if until > self._clock())
            alerts.extend(f"local_role_fallback:{role}" for role in paused_roles)
            penalties = {
                role: 0.5 if role in paused_roles else round(self._penalty(samples), 3) if samples else 0.0
                for role, samples in self._role_samples.items()
            }
            return {"counts": counts, "routes": dict(self._routes), "model_status": dict(self._statuses),
                    "average_response_render_ms": round(mean_ms, 2),
                    "http": {"status_counts": dict(self._requests), "recent_requests": recent,
                             "recent_5xx": errors, "recent_average_ms": round(average_http_ms, 2)},
                    "model_cooldown_active": model_paused, "alerts": alerts,
                    "role_penalties": penalties,
                    "local_roles": paused_roles, "webhook": dict(self._webhook_outcomes)}

    async def _send_new_alerts(self, client, url, notified):
        current = set(self.snapshot()["alerts"])
        new = sorted(current - notified)
        if new:
            try:
                response = await client.post(url, json={"service": "echomind-hospital", "alerts": new})
                response.raise_for_status()
            except httpx.HTTPError as exc:
                logger.warning("Hospital alert delivery failed (%s)", type(exc).__name__)
                outcome = "failed"
            else:
                outcome = "delivered"
            with self._lock:
                self._webhook_outcomes[outcome] += 1
        return current

    @asynccontextmanager
    async def webhook(self, url):
        async with httpx.AsyncClient(timeout=4, follow_redirects=False, trust_env=False) as client:
            parsed = httpx.URL(url)
            if parsed.scheme not in {"https", "http"} or not parsed.host or parsed.userinfo:
                raise ValueError("Hospital alert webhook must be an HTTP(S) URL without userinfo.")

            async def watch():
                notified = set()
                while True:
                    notified = await self._send_new_alerts(client, parsed, notified)
                    await asyncio.sleep(2)

            worker = asyncio.create_task(watch())
            try:
                yield
            finally:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker

    def prometheus(self):
        return generate_latest(self._registry), CONTENT_TYPE_LATEST

"""Process-local counters for the simulated hospital service."""

from collections import Counter
from threading import Lock

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter as Metric, Histogram, generate_latest


class HospitalMonitor:
    def __init__(self):
        self._lock = Lock()
        self._counts = Counter()
        self._routes = Counter()
        self._statuses = Counter()
        self._duration_ms = 0.0
        self._registry = CollectorRegistry()
        self._metrics = Metric("echomind_hospital_events", "Hospital workflow event totals", ["event"],
                               registry=self._registry)
        self._latency = Histogram("echomind_hospital_response_seconds", "Hospital response rendering duration",
                                  registry=self._registry)

    def record(self, trace, duration_ms):
        events = Counter(responses=1)
        routes, statuses = Counter(), Counter()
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
                statuses[f"{stage}:{status}"] += 1
                events["input_tokens"] += item.get("usage", {}).get("input_tokens", 0)
                events["output_tokens"] += item.get("usage", {}).get("output_tokens", 0)
                if item.get("stop_reason") == "max_tokens":
                    events["truncated_model_calls"] += 1
                degraded |= status not in {"ok", "structured_valid", "success"}
            if stage in ("retrieve", "working_memory", "history_memory") and status == "unavailable":
                degraded = True
            if stage in ("protocol", "composer") and item.get("response_complete") is False:
                events["incomplete"] = 1
        if degraded:
            events["degraded"] = 1
        with self._lock:
            self._counts.update(events)
            self._routes.update(routes)
            self._statuses.update(statuses)
            self._duration_ms += duration_ms
            self._latency.observe(duration_ms / 1000)
            for event, count in events.items():
                self._metrics.labels(event=event).inc(count)

    def snapshot(self):
        with self._lock:
            counts = {key: self._counts[key] for key in (
                "responses", "model_calls", "input_tokens", "output_tokens",
                "truncated_model_calls", "incomplete", "degraded",
            )}
            mean_ms = self._duration_ms / counts["responses"] if counts["responses"] else 0.0
            return {"counts": counts, "routes": dict(self._routes), "model_status": dict(self._statuses),
                    "average_response_render_ms": round(mean_ms, 2)}

    def prometheus(self):
        return generate_latest(self._registry), CONTENT_TYPE_LATEST

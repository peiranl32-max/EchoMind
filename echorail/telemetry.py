"""Project verified Runtime journal events into OpenTelemetry, without re-execution.

Pass emit_trace(runtime.trace(task), tracer) a host-owned tracer. The host owns
sampling and export. The CLI uses a private in-memory provider and writes local
audit JSON with nanosecond timestamps. It does not configure global telemetry.
"""
import argparse
import json
import sqlite3
from pathlib import Path

from .journal import Journal


# Only these fixed labels and nonnegative counters can leave the journal.
# Role/tool names are application-controlled and become per-task ordinals.
_PHASES = {
    "model_started": ("decision", {"decision", "model_rejected"}),
    "tool_started": ("tool", {"tool_result", "tool_timeout"}),
    "approval_requested": ("approval", {"approved"}),
    "checking": ("reconciliation", {"reconciled", "retry"}),
    "paused": ("pause", {"resumed"}),
}
_EVENTS = set(_PHASES) | {
    "created", "stopped", "decision", "model_rejected", "tool_result", "tool_timeout",
    "approved", "reconciled", "retry", "resumed", "cache_hit", "handoff", "planned",
}
_STATES = {"running", "paused", "approval", "completed", "rejected", "failed", "uncertain"}
_REASONS = {
    "approval_denied", "model_interrupted", "step_budget", "context_budget", "timeout",
    "model_error", "invalid_decision", "role_denied", "tool_denied", "invalid_arguments",
    "tool_budget", "invalid_result", "recovery_disabled", "missing_reconciliation",
    "unverified_write", "retry_budget", "tool_error", "max_tokens", "invalid_protocol",
    "missing_precondition", "unverified_answer", "abstained", "unavailable_action",
    "incomplete_evidence", "invalid_tool",
}


def _number(n):
    return type(n) is int and 0 <= n < 2**63


def _project(events):
    if not events or events[0].get("event") != "created":
        raise ValueError("Expected a complete journal prefix")
    rows, roles, tools = [], {}, {}
    inputs = outputs = metered = started = 0
    for index, event in enumerate(events, 1):
        ts = event["time_ns"]
        if not _number(ts) or event["seq"] != index or (rows and ts < rows[-1][1]):
            raise ValueError("Invalid order or clock regression in journal")
        name = event["event"] if event["event"] in _EVENTS else "other"
        attrs = {"seq": index, "status": event["status"] if event["status"] in _STATES else "other",
                 "role_index": roles.setdefault(event["role"], len(roles))}
        if "tool" in event:
            attrs["tool_index"] = tools.setdefault(event["tool"], len(tools))
        if event.get("reason") is not None:
            attrs["reason"] = event["reason"] if event["reason"] in _REASONS else "other"
        for key in ("steps", "tool_calls", "estimated_tokens", "estimated_input", "attempt"):
            if _number(event.get(key)):
                attrs[key] = event[key]
        started += name == "model_started"
        if name in ("decision", "model_rejected"):
            usage = event["action" if name == "decision" else "usage"]
            if all(_number(usage.get(k)) for k in ("input_tokens", "output_tokens")):
                metered += 1
                inputs += usage["input_tokens"]
                outputs += usage["output_tokens"]
                attrs.update(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"])
        rows.append((name, ts, attrs))
    summary = {k: v for k, v in rows[-1][2].items()
               if k in ("steps", "tool_calls", "estimated_tokens", "status", "reason")}
    summary.update(event_count=len(rows), metered_steps=metered, decision_attempts=started)
    if metered:
        summary.update(metered_input_tokens=inputs, metered_output_tokens=outputs)
    return rows, summary


def emit_trace(events, tracer):
    """Emit one independent task and its phases. Return the attempted span count.

    Clock values measure recorded boundaries, including time spent awaiting a
    restart. An unmatched phase ends at the snapshot and is marked incomplete.
    """
    from opentelemetry.context import Context
    from opentelemetry.trace import StatusCode, set_span_in_context

    rows, summary = _project(events)
    root = tracer.start_span("echorail.task", context=Context(),
                             start_time=rows[0][1], attributes=summary)
    count = 1
    try:
        parent = set_span_in_context(root, context=Context())
        for i, (name, ts, attrs) in enumerate(rows):
            root.add_event(name, attributes=attrs, timestamp=ts)
            # Runtime.start(pause=True) records 'created' in the paused state.
            if name == "created" and attrs["status"] == "paused":
                name = "paused"
            if name not in _PHASES:
                continue
            # Each runtime phase is synchronous. The next journal entry is
            # either its result, a stop, or evidence of a lost response.
            phase, endings = _PHASES[name]
            end, end_ts, details = rows[min(i + 1, len(rows) - 1)]
            outcome = end if end in endings or end == "stopped" else "incomplete"
            span = tracer.start_span("echorail." + phase, context=parent, start_time=ts,
                                     attributes={**attrs, "outcome": outcome})
            count += 1
            try:
                if outcome != "incomplete":
                    span.add_event(end, attributes=details, timestamp=end_ts)
                if end in ("tool_timeout", "model_rejected") or details["status"] in ("uncertain", "failed"):
                    span.set_status(StatusCode.ERROR)
                elif end in endings:
                    span.set_status(StatusCode.OK)
            finally:
                span.end(end_time=end_ts)
        if summary["status"] in ("uncertain", "failed"):
            root.set_status(StatusCode.ERROR)
        elif summary["status"] == "completed":
            root.set_status(StatusCode.OK)
    finally:
        root.end(end_time=rows[-1][1])
    return count


def local_spans(events):
    """Collect OTel spans for offline inspection. No resource/environment detector."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import SpanLimits, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    exporter = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource({"service.name": "echorail"}), sampler=ALWAYS_ON,
                              span_limits=SpanLimits(max_events=max(len(events), 1)), shutdown_on_exit=False)
    try:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        count = emit_trace(events, provider.get_tracer("echorail"))
        spans = exporter.get_finished_spans()
        if len(spans) != count or any(s.dropped_events or s.dropped_attributes for s in spans):
            raise RuntimeError("Disabled or incomplete telemetry")
        return [{
            "name": s.name, "trace_id": f"{s.context.trace_id:032x}", "span_id": f"{s.context.span_id:016x}",
            "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
            "start_ns": s.start_time, "end_ns": s.end_time, "status": s.status.status_code.name,
            "attributes": dict(s.attributes),
            "events": [{"name": e.name, "time_ns": e.timestamp, "attributes": dict(e.attributes)}
                       for e in s.events],
        } for s in sorted(spans, key=lambda span: (span.parent is not None, span.start_time))]
    finally:
        provider.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        events = Journal(args.db, readonly=True).trace(args.task)
        spans = local_spans(events)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump({"format": "echorail.otel.v1", "spans": spans}, stream, indent=2)
    except ImportError:
        parser.error("Local export requires the optional opentelemetry-sdk package")
    except (OSError, sqlite3.Error, KeyError, ValueError, RuntimeError) as error:
        parser.error("Cannot export journal to a new file (" + type(error).__name__ + ")")
    print(f"Exported {len(spans)} spans")


if __name__ == "__main__":
    main()

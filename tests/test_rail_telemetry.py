"""Only local SDK spans. No collector, model transport or business credentials."""
import json
from dataclasses import replace

import pytest

from echorail.contracts import Application, Decision, Policy, Tool
from echorail.models import InvalidOutput
from echorail.runtime import Runtime
from echorail.telemetry import emit_trace, local_spans, main


pytest.importorskip("opentelemetry.sdk.trace")


def _application(action):
    def decide(ctx):
        if ctx["results"]:
            return Decision(answer={"answer": "private-final"}, input_tokens=16, output_tokens=3)
        return Decision(tool="private-tool", arguments={"target": "private-order"},
                        input_tokens=12, output_tokens=8)

    return Application("private-app", "private-role", decide,
                       {"private-tool": Tool(action, write=True,
                                            reconcile=lambda *_: {"private-result": True},
                                            schema={"target": str})},
                       Policy(("private-tool",), approval_required=("private-tool",)))


def test_read_only_cli_and_sdk_hide_all_business_content(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "secret=private-resource")
    calls = []
    app = _application(lambda *_: calls.append(1) or {"private-result": True})
    db, output = tmp_path / "private-journal", tmp_path / "audit.json"
    task = "private-task"
    runtime = Runtime(db, app)
    approval = runtime.start(task, {"note": "private-facts"}, history=["private-message"])["approval"]
    runtime.resume(task, approve=True, approval_key=approval["key"])
    original = db.read_bytes()
    events = runtime.trace(task)
    main([str(db), task, "--output", str(output)])
    assert db.read_bytes() == original and calls == [1]
    data = output.read_text(encoding="utf-8")
    assert "private-" not in data and approval["key"] not in data
    assert all(row["hash"] not in data for row in events)
    root, *children = json.loads(data)["spans"]
    assert root["name"] == "echorail.task" and root["parent_id"] is None and root["status"] == "OK"
    assert (root["start_ns"], root["end_ns"]) == (events[0]["time_ns"], events[-1]["time_ns"])
    assert all(span["parent_id"] == root["span_id"] and span["trace_id"] == root["trace_id"] for span in children)
    assert [s["name"] for s in children] == [
        "echorail.decision", "echorail.approval", "echorail.tool", "echorail.decision"]
    assert [(e["time_ns"], e["name"]) for e in root["events"]] == [
        (e["time_ns"], e["event"]) for e in events]
    assert root["attributes"]["metered_input_tokens"] == 28
    assert root["attributes"]["metered_output_tokens"] == 11
    assert children[1]["attributes"]["outcome"] == "approved"
    assert children[1]["end_ns"] == next(e["time_ns"] for e in events if e["event"] == "approved")
    with pytest.raises(SystemExit):
        main([str(db), task, "--output", str(output)])
    assert data == output.read_text(encoding="utf-8")
    assert "private-" not in str(capsys.readouterr())


def test_rejected_model_usage_is_visible_without_untrusted_reason(tmp_path):
    def reject(ctx):
        raise InvalidOutput("private-diagnostic", {"input_tokens": 36, "output_tokens": 5})

    app = replace(_application(lambda *_: pytest.fail()), model=reject)
    runtime = Runtime(tmp_path / "db", app)
    runtime.start("task", {})
    spans = local_spans(runtime.trace("task"))
    assert "private-" not in json.dumps(spans)
    assert [span["status"] for span in spans] == ["ERROR", "ERROR"]
    assert spans[0]["attributes"]["reason"] == "other"
    assert spans[1]["events"][0]["attributes"]["output_tokens"] == 5
    assert spans[0]["attributes"]["metered_input_tokens"] == 36


def test_timeout_reconciliation_and_refusal_are_separate(tmp_path):
    def timeout(*_):
        raise TimeoutError

    runtime = Runtime(tmp_path / "db", _application(timeout))
    for task, grant in (("yes", True), ("no", False)):
        pending = runtime.start(task, {})["approval"]
        prefix = local_spans(runtime.trace(task))
        assert prefix[0]["status"] == "UNSET"
        assert prefix[-1]["attributes"]["outcome"] == "incomplete"
        runtime.resume(task, approve=grant, approval_key=pending["key"])
    root, _, _, attempt, check, _ = local_spans(runtime.trace("yes"))
    assert root["status"] == "OK" and attempt["status"] == "ERROR"
    assert attempt["attributes"]["outcome"] == "tool_timeout"
    assert check["name"] == "echorail.reconciliation" and check["attributes"]["outcome"] == "reconciled"
    refused = local_spans(runtime.trace("no"))
    assert refused[0]["attributes"]["reason"] == "approval_denied"
    assert refused[0]["attributes"]["status"] == "rejected"
    assert refused[-1]["name"] == "echorail.approval"
    assert refused[-1]["events"][0]["attributes"]["reason"] == "approval_denied"


def test_host_owned_tracer_is_isolated_from_current_span(tmp_path):
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    rt = Runtime(tmp_path / "db", _application(lambda *_: pytest.fail()))
    rt.start("task", {}, pause=True)
    rt.resume("task")
    events = rt.trace("task")
    provider = TracerProvider(resource=Resource({}), shutdown_on_exit=False)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    try:
        with tracer.start_as_current_span("unrelated"):
            assert emit_trace(events, tracer) == 4
        spans = exporter.get_finished_spans()
        root = next(s for s in spans if s.name == "echorail.task")
        assert root.parent is None
        assert spans[-1].name == "unrelated" and root.context.trace_id != spans[-1].context.trace_id
        with pytest.raises(ValueError):
            emit_trace(events[1:], tracer)
        assert len(exporter.get_finished_spans()) == 5
    finally:
        provider.shutdown()


def test_missing_journal_does_not_create_a_db_or_log_task_name(tmp_path, capsys):
    db = tmp_path / "absent"
    with pytest.raises(SystemExit):
        main([str(db), "private-task", "--output", str(tmp_path / "report")])
    assert not list(tmp_path.iterdir())
    assert "private-task" not in capsys.readouterr().err

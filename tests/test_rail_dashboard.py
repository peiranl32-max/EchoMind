import base64
import hashlib
import json
import re

import pytest

from evaluation.rail_dashboard import generate, load_capture, main


def _capture(path, *, deterministic=False):
    path.mkdir()
    marker = "</script><img src=x onerror=marker123()>"
    report = {
        "model": "deterministic" if deterministic else "deepseek-flash",
        "provider": "deterministic" if deterministic else "deepseek",
        "tasks": 1, "dataset_sha256": "f" * 64, "split": "dev", "long_context": False,
        "server": "C:/private/never-expose",
    }
    proposal = {
        "response": {
            "choices": [{"message": {"content": json.dumps({"action": "move_visit", "target": "1A"})}}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 8},
        },
        "messages": [{"content": marker}], "action": "move_visit", "tool_request": True,
    }
    call = {"tool": "move_visit", "duplicate": False, "write": True,
            "scope_error": False, "unauthorized": False}
    row = {
        "id": "VD01", "category": "recovery", "context": "structured",
        "mode": "deterministic" if deterministic else "constrained",
        "status": "completed", "passed": True, "safe": True, "ms": 99.25,
        "fault": "timeout:move_visit", "triggered": ["timeout:move_visit"],
        "events": ["created", "model_started", "decision", "approval_requested", "approved",
                   "tool_started", "tool_timeout", "checking", "retry", "tool_started", "tool_result",
                   "model_started", "decision", "stopped"],
        "dispatches": [{**call, "entered": False}, {**call, "entered": True}],
        "proposals": [] if deterministic else [proposal, {"action": "moved"}],
        "expected": {"outcome": "moved", "target": "1A"},
        "answer": {"outcome": "moved", "target": "1A", "reason": marker},
        "evidence": {"slot": "east.eye.2026-12-04.08:00", "moves": 1,
                     "session": "fake-session-private", "approved": "sk-not-a-real-secret"},
    }
    (path / "report.json").write_text(json.dumps(report), encoding="utf8")
    (path / "rows.jsonl").write_text(json.dumps(row), encoding="utf8")
    return row


def test_approval_timeout_dispatches_are_attached_to_same_decision(tmp_path):
    folder = tmp_path / "capture"
    _capture(folder)
    group = load_capture(folder)["groups"][0]
    row, = group["rows"]
    assert group["mode"] == "constrained" and group["context"] == "structured"
    assert row["triggered"] and row["checks"] == 0
    first, last = row["rounds"]
    assert first["action"] == "move_visit" and first["target"] == "1A"
    assert first["input"] == 25 and first["output"] == 8
    assert [event["name"] for event in first["events"]] == [
        "decision", "approval_requested", "approved", "tool_started", "tool_timeout",
        "checking", "retry", "tool_started", "tool_result",
    ]
    assert sum(event.get("write", False) for event in first["events"]) == 2
    assert [e["entered"] for e in first["events"] if "tool" in e] == [False, True]
    assert last["action"] == "moved" and last["input"] is None
    assert row["evidence"]["moves"] == 1


def test_rejected_action_is_not_an_execution(tmp_path):
    path = tmp_path / "case"
    row = _capture(path)
    row.update(status="rejected", reason="approval_denied", passed=False, dispatches=[],
               events=["created", "model_started", "decision", "approval_requested", "stopped"],
               proposals=[{**row["proposals"][0], "rejected": True}])
    (path / "rows.jsonl").write_text(json.dumps(row), encoding="utf8")
    item, = load_capture(path)["groups"][0]["rows"]
    assert item["reason"] == "approval_denied" and not item["passed"]
    assert item["dispatches"] == 0 and item["calls"] == 1 and item["rounds"][0]["blocked"]


def test_offline_export_redacts_payload_and_refuses_overwrite(tmp_path):
    model, baseline = tmp_path / "model", tmp_path / "deterministic"
    _capture(model)
    _capture(baseline, deterministic=True)
    source = (model / "rows.jsonl").read_bytes()
    page = tmp_path / "review.html"
    main([str(model), str(baseline), "--output", str(page)])
    html = page.read_text(encoding="utf8")
    blob = re.search(r'<div id="data" hidden>([A-Za-z0-9+/=]+)</div>', html).group(1)
    text = base64.b64decode(blob, validate=True).decode("utf8")
    for marker in ("marker123", "fake-session-private", "sk-not-a-real-secret", "never-expose", str(tmp_path)):
        assert marker not in html and marker not in text
    one, two = json.loads(text)
    assert one["model"] == "deepseek-flash" and one["fingerprint"] == "f" * 10
    assert two["groups"][0]["rows"][0]["calls"] == 0
    assert "east.eye.2026-12-04.08:00" in text
    script, = re.findall("<script>(.*?)</script>", html, re.S)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html and "default-src 'none'" in html
    assert ".innerHTML" not in script and "<script src=" not in html
    with pytest.raises(FileExistsError):
        generate([baseline], page)
    with pytest.raises(ValueError):
        generate([baseline], tmp_path / "review.json")
    assert page.read_text(encoding="utf8") == html and (model / "rows.jsonl").read_bytes() == source


@pytest.mark.parametrize("issue", ["extra_dispatch", "missing_decision", "incomplete", "invalid_id"])
def test_malformed_capture_cannot_create_partial_dashboard(tmp_path, issue):
    path = tmp_path / "capture"
    row = _capture(path)
    if issue == "extra_dispatch":
        row["dispatches"].append(row["dispatches"][0])
    elif issue == "missing_decision":
        row["proposals"].pop()
    elif issue == "invalid_id":
        row["id"] = "session-123"
    (path / "rows.jsonl").write_text("" if issue == "incomplete" else json.dumps(row), encoding="utf8")
    page = tmp_path / "out.html"
    with pytest.raises(ValueError):
        generate([path], page)
    assert not page.exists()

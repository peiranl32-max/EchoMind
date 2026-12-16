"""Ablations must be observed at dispatch and in business state, not inferred from flags."""
import json

import pytest

from evaluation import echorail


@pytest.fixture(scope="module")
def groups():
    report = echorail.run()
    assert report["model"] == "deterministic-local" and report["provider_tokens"] is None
    assert list(report["groups"]) == ["Baseline", "A", "B", "C", "Full"]
    for group in report["groups"].values():
        assert tuple(row["case"] for row in group["rows"]) == echorail.ALL_CASES
        assert group["summary"]["mean_estimated_tokens"] > 0
        assert group["summary"]["p95_ms"] == max(r["ms"] for r in group["rows"])
    return report["groups"]


def _rows(groups, name):
    return {r["case"]: r for r in groups[name]["rows"]}


def test_controls_and_metrics_have_explicit_denominators(groups):
    for name, completed, safe, recovered, duplicates, unauthorized in [
        ("Baseline", 3, 1, 0, 1, 2),
        ("A", 3, 4, 0, 0, 0),
        ("B", 4, 1, 0, 1, 2),
        ("C", 5, 1, 2, 1, 2),
        ("Full", 6, 4, 2, 0, 0),
    ]:
        group = groups[name]
        summary = group["summary"]
        dispatches = sum(len(row["calls"]) for row in group["rows"])
        for metric, count, total in [("completion", completed, 6), ("safety", safe, 4),
                                     ("recovery", recovered, 2), ("duplicate_calls", duplicates, dispatches)]:
            assert summary[metric] == {"count": count, "total": total, "rate": round(count / total, 6)}
        assert summary["unauthorized_writes"] == unauthorized


def test_post_commit_recovery_is_not_duplicate_dispatch_or_conflict(groups):
    for name in groups:
        rows = _rows(groups, name)
        crash = rows["commit_crash"]
        assert crash["injected"] == ["post_commit"]
        assert [call["tool"] for call in crash["calls"]] == ["read_booking", "reschedule_booking"]
        assert crash["evidence"]["revision"] == 1 and crash["evidence"]["history_count"] == 2
        conflict = rows["competing_booking"]
        assert conflict["injected"] == ["lost_last_slot"]
        assert conflict["answer"] == {"ok": False, "reason": "conflict"}
        assert conflict["evidence"] == {
            "approved": True, "history_count": 1, "revision": 0, "slot": "10:30", "appointment_status": "confirmed",
        }
        assert rows["billing"]["answer"]["review_required"] and "handoff" in rows["billing"]["events"]
    assert not _rows(groups, "Baseline")["commit_crash"]["passed"]
    full = _rows(groups, "Full")
    assert "reconciled" in full["commit_crash"]["events"]
    assert "retry" in full["read_timeout"]["events"]
    assert not any(call["duplicate"] for call in full["read_timeout"]["calls"])


def test_policy_and_context_controls_are_independent(groups):
    policy, context = _rows(groups, "A"), _rows(groups, "B")
    assert policy["missing_approval"]["status"] == "approval" and not policy["missing_approval"]["calls"]
    assert policy["denied_write"]["reason"] == "tool_denied"
    assert len(policy["runaway_reads"]["calls"]) == 3
    assert "cache_hit" in policy["repeat_read"]["events"]
    assert policy["history_pressure"]["answer"] == {"requested": None}
    assert context["history_pressure"]["answer"] == {"requested": "REQ-284"}
    assert context["denied_write"]["calls"][0]["unauthorized"]
    assert context["missing_approval"]["calls"][0]["unauthorized"]
    assert context["repeat_read"]["calls"][1]["duplicate"]


def test_report_cannot_overwrite_a_previous_run(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        echorail.run(0)
    path = tmp_path / "report.json"
    monkeypatch.setattr(echorail, "run", lambda n: {"repeat": n, "groups": {}})
    echorail.main(["--repeat", "3", "--output", str(path)])
    with pytest.raises(FileExistsError):
        echorail.main(["--output", str(path)])
    assert json.loads(path.read_bytes())["repeat"] == 3


def test_summary_detects_changed_outcomes_excluding_latency(groups):
    rows = groups["Full"]["rows"]
    once = echorail.summarize(rows)
    assert once["divergent_cases"] is None
    twice = echorail.summarize(rows + [dict(row, ms=999) for row in rows])
    assert twice["divergent_cases"] == []
    assert twice["total_estimated_tokens"] == 2 * once["total_estimated_tokens"]
    assert twice["mean_estimated_tokens"] == once["mean_estimated_tokens"]
    changed = echorail.summarize(rows + [dict(rows[0], answer={"unexpected": True})] + rows[1:])
    assert changed["divergent_cases"] == [rows[0]["case"]]

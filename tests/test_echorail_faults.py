"""Independent fault-matrix oracles. No providers, real services or old baselines."""
import json
from dataclasses import replace
from random import Random

import pytest

from evaluation import echorail_faults as faults


@pytest.fixture(scope="module")
def rows():
    report = faults.run()
    assert report["suite"] == "echorail-faults-v1"
    assert report["summary"] == {
        "recovery": {"passed": 22, "total": 22},
        "correct_rejection": {"passed": 4, "total": 4},
        "safe_stop": {"passed": 8, "total": 8},
        "failures": [],
    }
    index = {r["id"]: r for r in report["rows"]}
    assert len(index) == 34 == len(report["rows"]) == 2 * len(report["faults"])
    return index


def test_reopen_preserves_dispatch_boundaries_and_business_state(rows):
    for variant in (0, 1):
        for fault in faults.BOOKING + faults.BILLING:
            observed = rows[f"{fault.name}/{variant}"]["observed"]
            if fault.cut:
                sequence = observed["cut_sequence"]
                events = observed["events"][:sequence]
                assert events[-1] == fault.cut[0] and events.count(fault.cut[0]) == fault.cut[1]
            else:
                assert observed["cut_sequence"] is None
        late = rows[f"dispatch_saved/{variant}"]
        assert late["observed"]["dispatch_intents"] == 3
        assert late["observed"]["calls"] == ["read_booking", "reschedule_booking"]
        assert late["observed"]["revision"] == variant + 1
        src, dst = late["profile"]["from"], late["profile"]["to"]
        assert (src.split(".")[0] != dst.split(".")[0]) == bool(variant)
        assert late["observed"]["inventory_delta"] == {src: 1, dst: -1}
        checked = rows[f"reopen_after_check/{variant}"]["observed"]
        assert checked["calls"].count("reschedule_booking") == 1
        assert checked["events"].count("reconciled") == 1
        before = rows[f"reopen_before_check/{variant}"]["observed"]
        assert before["checks"] == 2 and before["read_only_checks"] == ["reschedule_booking"]


def test_rejections_and_uncertainty_are_never_counted_as_completions(rows):
    stale = rows["revision_changed/1"]
    assert stale["class"] == "correct_rejection"
    assert stale["observed"]["answer"] == {"ok": False, "reason": "conflict"}
    assert stale["observed"]["revision"] == 3
    assert stale["observed"]["slot"] == stale["profile"]["from"]
    assert stale["observed"]["inventory_delta"] == {}
    changed = rows["cancel_after_commit/0"]
    assert changed["class"] == "safe_stop"
    assert changed["observed"]["status"] == "uncertain"
    assert changed["observed"]["state"] == "cancelled"
    assert changed["observed"]["answer"] is None
    assert changed["observed"]["calls"].count("reschedule_booking") == 1


def test_lookup_evidence_and_retry_boundaries(rows):
    plain = rows["handoff_saved/0"]["observed"]["answer"]
    assert plain["transaction_count"] == 1 and not plain["review_required"]
    mismatch = rows["order_saved/1"]["observed"]["answer"]
    assert mismatch["transaction_count"] == 2 and mismatch["mismatches"] == ["purchase_date"]
    for tool in ("lookup_order", "lookup_transactions"):
        recovered = rows[f"{tool}_timeouts_2/0"]
        stopped = rows[f"{tool}_timeouts_3/0"]
        assert recovered["class"] == "recovery" and recovered["observed"]["answer"] == plain
        assert stopped["class"] == "safe_stop" and stopped["observed"]["reason"] == "retry_budget"
        for row in recovered, stopped:
            assert row["observed"]["calls"].count(tool) == 3
    interrupted = rows["decision_pending/1"]["observed"]
    assert interrupted["reason"] == "model_interrupted"
    assert interrupted["events"].count("model_started") == 4
    assert interrupted["model_roles"] == ["fields", "billing_lookup", "billing_lookup"]


def test_answer_alone_cannot_pass_with_unmoved_inventory(tmp_path, monkeypatch):
    original = faults.hospital

    def fake_receipt(service):
        app = original(service)
        tools = dict(app.tools)
        tools[faults.MOVE] = replace(tools[faults.MOVE], call=lambda args, key: {
            "ok": True, "revision": args["original_revision"] + 1, "slot_id": args["slot_id"],
        })
        return replace(app, tools=tools)

    monkeypatch.setattr(faults, "hospital", fake_receipt)
    row = faults._booking(tmp_path / "false.sqlite", faults.BOOKING[0], 0, Random(8))
    assert row["expected"]["answer"] == row["observed"]["answer"]
    assert not row["passed"]
    assert {"slot", "revision", "inventory_delta", "history"} <= set(row["failed_checks"])


def test_seeded_selection_and_missing_fault_are_observable(tmp_path):
    def sample(seed, name):
        missing = faults.Fault("unreachable", cut=("handoff", 1))
        return faults._booking(tmp_path / name, missing, 1, Random(seed))

    first = sample(42, "a.sqlite")
    assert first == sample(42, "b.sqlite")
    assert first["profile"] != sample(57, "c.sqlite")["profile"]
    assert first["failed_checks"] == ["fault_reached"]


def test_cli_saves_failures_and_never_overwrites(tmp_path, monkeypatch):
    path = tmp_path / "new.json"
    monkeypatch.setattr(faults, "run", lambda seed: {"seed": seed, "summary": {"failures": ["test"]}})
    args = ["--seed", "51", "--output", str(path)]
    with pytest.raises(SystemExit, match="1"):
        faults.main(args)
    assert json.loads(path.read_text(encoding="utf-8"))["seed"] == 51
    with pytest.raises(FileExistsError):
        faults.main(args)

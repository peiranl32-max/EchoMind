"""The original A/B/C/D captures stay frozen. No live clients are needed."""
import json
from io import StringIO

import pytest

from echorail.experiment import Mechanisms, run_task
from echorail.providers import Chat
from evaluation.rail_ablation import CELLS, FACTORS, analyze, compare, execute
from evaluation.rail_compare import ADAPTERS, suite
from evaluation.rail_intervention import FIXTURES, Recorder


def test_hard_limits_and_no_repeat():
    calls = []

    def echo(messages):
        calls.append(messages)
        return {}

    log = StringIO()
    recorder = Recorder(echo, log)
    for task in range(36):
        for step in range(2, 9):
            recorder.request("continuation", str(task), step, [])
    with pytest.raises(ValueError):
        recorder.request("continuation", "extra", 2, [])
    recorder.request("probe", "B09", "menu", [])
    with pytest.raises(ValueError):
        recorder.request("probe", "B09", "menu", [])
    for i in range(47):
        recorder.request("probe", str(i), "menu", [])
    with pytest.raises(ValueError):
        recorder.request("probe", "next", "menu", [])
    assert len(calls) == 300 and len(log.getvalue().splitlines()) == 600


def test_invalid_settings_and_missing_decision(tmp_path):
    with pytest.raises(ValueError):
        Mechanisms(1, True, False)
    case = next(c for c in suite("holdout") if c["id"] == "B01")
    with pytest.raises(ValueError, match="candidate menu"):
        run_task(ADAPTERS["B"].build(case, tmp_path), case, tmp_path / "never", "autonomous",
                 mechanisms=Mechanisms(True, False, True))
    source = dict(id="B01", mode="constrained", context="structured", proposals=[
        dict(messages=[], request_hash="corrupt", response={"model": "test"})])
    with pytest.raises(ValueError, match="Corrupt"):
        execute(case, "101", tmp_path / "corrupt", source)
    from echorail.journal import digest
    source["proposals"][0]["request_hash"] = digest([])
    r = execute(case, "101", tmp_path / "changed", source)
    assert r["passed"] is None and not r["covered"] and r["missing"] == "changed_prompt"


def test_pairing_excludes_missing_records_from_both_sides():
    keys = ["passed", "triggered", "attempts", "entered", "cache_hits", "repeat_reads", "recovery_reads",
            "writes", "duplicate_writes", "checks", "reconciled", "rejected_tools", "tokens_in_trace"]
    rows = [dict(dict.fromkeys(keys, 0), cell=cell, id="R27", fault="timeout:clarify", covered=cell != "011",
                 reason=None, status="completed") for cell in CELLS]
    groups, edges = compare(rows)
    assert groups["011"]["missing"] == 1
    assert len(edges) == 12
    assert sum(1 for d in edges.values() if d["excluded"] == ["R27"]) == 3
    for edge, values in edges.items():
        x, y = edge.split("->")
        assert [FACTORS[i] for i in range(3) if x[i] != y[i]] == [values["factor"]]


@pytest.mark.parametrize("provider,passes", [
    ("deepseek", [74, 110, 74, 110, 78, 114, 78, 114]),
    ("qwen", [7, 10, 7, 10, 48, 72, 48, 72]),
])
def test_all_frozen_cells_and_diagnostics(tmp_path, monkeypatch, provider, passes):
    def block(*args, **kwargs):
        pytest.fail("Offline analysis must not call a model")

    monkeypatch.setattr(Chat, "__call__", block)
    extra = FIXTURES / "qwen-cache-extra.json" if provider == "qwen" else None
    path = FIXTURES / (provider + "-ablation.json")
    out = tmp_path / "out"
    data = analyze(path, out, local_extra=extra)
    assert data["replay_model_calls"] == 0
    assert [v["passed"] for v in data["cells"].values()] == passes
    assert all(v["covered"] == 120 and v["duplicate_writes"] == 0 for v in data["cells"].values())
    assert not any(v["excluded"] for v in data["contrasts"].values())
    assert len(data["points"]) == 48
    assert all(item["progress_visible"] for item in data["diagnosis"])
    rows = {(r["cell"], r["id"]): r for r in map(json.loads, (out/"cells.jsonl").read_text(encoding="utf8").splitlines())}
    assert len(rows) == 960
    if provider == "deepseek":
        assert data["probes"]["index"]["original"] == {"abstain": 6}
        assert data["probes"]["index"]["menu"] == {"progress": 4, "other": 2}
        assert data["probes"]["index"]["abstain"] == {"progress": 3, "abstain": 3}
        assert data["probes"]["controls"]["abstain"] == {"progress": 6}
        assert len(data["contrasts"]["001->101"]["lost"]) == 5
        assert data["cells"]["111"]["recovery_reads"] == 13
        assert rows["001", "R35"]["reconciled"] == rows["001", "R35"]["writes"] == 1
        assert rows["000", "R35"]["reason"] == "recovery_disabled"
        assert rows["001", "B20"]["attempts"] == rows["001", "B20"]["entered"] + 1
    else:
        assert data["cells"]["101"]["repeat_reads"] == 36
        assert data["cells"]["111"]["repeat_reads"] == 0
        assert rows["011", "R27"]["reason"] == "step_budget"
        assert rows["001", "R27"]["reason"] == "tool_budget"
        assert rows["011", "R27"]["entered"] == 1
    with pytest.raises(FileExistsError):
        analyze(path, out)

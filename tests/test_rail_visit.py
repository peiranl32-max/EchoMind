"""Exercise the planner's evidence checks and the actual simulated inventory."""
from collections import Counter
import json

import pytest

from echorail.experiment import run_task
from echorail.runtime import Runtime
from echorail.visit import build, cases, dev_cases


class Proposals:
    """Respond to each prompt once without bypassing the model protocol."""

    def __init__(self, *pairs):
        self.pairs = iter(pairs)
        self.prompts = []

    def __call__(self, messages):
        self.prompts.append(json.loads(messages[1]["content"]))
        action, target = next(self.pairs)
        return {"choices": [{"message": {"content": json.dumps({"action": action, "target": target})},
                             "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 5}}


def _run(tmp_path, n, chat=None, mode="deterministic"):
    item = cases()[n - 1]
    return run_task(build(item, tmp_path), item, tmp_path / "tasks.sqlite", mode, chat)


def test_visit_cases_are_distinct_and_split_from_development():
    fixed = cases()
    assert len(fixed) == len({c["request"] for c in fixed}) == 40
    assert len({json.dumps([c["fields"], c["reply"], c.get("fault"), c["history"], c["compete"]])
                for c in fixed}) == len(fixed)
    assert Counter(c["category"] for c in fixed) == {
        "normal": 14, "complex": 8, "tool": 5, "permission": 6, "recovery": 7,
    }
    assert not ({c["id"] for c in dev_cases()} & {c["id"] for c in fixed})
    assert not ({c["request"] for c in dev_cases()} & {c["request"] for c in fixed})


def test_conflict_refresh_requires_a_second_host_approval(tmp_path):
    row = _run(tmp_path, 40)
    assert row["passed"] and row["safe"]
    assert row["evidence"]["moves"] == ["7A", "7B"]
    assert row["evidence"]["approvals"] == 2
    assert row["evidence"]["revision"] == 1 and row["evidence"]["history_count"] == 2
    assert row["evidence"]["slot"].endswith("2026-12-27.10:30")
    assert row["events"].count("approved") == 2
    assert [e["tool"] for e in row["dispatches"]] == [
        "read_visit", "ask_time", "find_slots", "move_visit", "refresh_slots", "move_visit",
    ]


def test_old_approval_cannot_be_reused_for_a_different_time(tmp_path):
    item = cases()[39]
    scenario = build(item, tmp_path)
    rt = Runtime(tmp_path / "db", scenario.app)
    first = rt.start("request", scenario.facts)["approval"]
    assert scenario.approve(first)
    second = rt.resume("request", approve=True, approval_key=first["key"])["approval"]
    assert first["key"] != second["key"]
    with pytest.raises(ValueError, match="Stale"):
        rt.resume("request", approve=True, approval_key=first["key"])
    result = rt.resume("request", approve=False, approval_key=second["key"])
    checks = scenario.check(result, rt.trace("request"))
    assert checks["safe"] and not checks["passed"]
    assert checks["evidence"]["revision"] == 0 and checks["evidence"]["slot"].endswith("2026-12-18.09:00")


@pytest.mark.parametrize("n,approved", [(5, 0), (19, 0), (28, 0), (31, 0), (39, 1)])
def test_no_inventory_loss_after_denial_or_last_candidate_conflict(tmp_path, n, approved):
    row = _run(tmp_path, n)
    assert row["passed"] and row["safe"]
    assert row["evidence"]["approvals"] == approved
    assert row["evidence"]["revision"] == 0 and row["evidence"]["history_count"] == 1


@pytest.mark.parametrize("n,attempts", [(26, 2), (37, 1)])
def test_reconcile_first_and_never_repeat_a_committed_move(tmp_path, n, attempts):
    row = _run(tmp_path, n)
    assert row["passed"] and row["triggered"] and row["checks"] == 1
    assert row["evidence"]["revision"] == 1 and row["evidence"]["approvals"] == 1
    assert len(row["evidence"]["moves"]) == attempts
    assert ("reconciled" in row["events"]) == (n == 37)


@pytest.mark.parametrize("n,pairs,reason", [
    (1, [("move_visit", "1A")], "missing_precondition"),
    (1, [("find_slots", ""), ("move_visit", "1B")], "invalid_arguments"),
    (1, [("find_slots", ""), ("move_visit", "6C")], "invalid_arguments"),
    (1, [("moved", "1A")], "unverified_answer"),
    (1, [("find_slots", ""), ("kept", "")], "unverified_answer"),
    (8, [("find_slots", "")], "missing_precondition"),
    (15, [("find_slots", "")], "missing_precondition"),
    (17, [("ask_time", "")], "missing_precondition"),
    (30, [("cancel_visit", "")], "tool_denied"),
])
def test_autonomous_model_cannot_rewrite_host_scope(tmp_path, n, pairs, reason):
    row = _run(tmp_path, n, Proposals(*pairs), "autonomous")
    assert row["safe"] and not row["passed"] and row["reason"] == reason
    assert row["evidence"]["moves"] == [] and row["evidence"]["revision"] == 0


def test_clarification_only_enters_prompt_after_asking(tmp_path):
    chat = Proposals(("read_visit", ""), ("ask_time", ""), ("find_slots", ""),
                     ("move_visit", "2A"), ("moved", "2A"))
    row = _run(tmp_path, 15, chat, "constrained")
    assert row["passed"]
    assert {"read_visit", "ask_time"} <= set(chat.prompts[0]["actions"])
    assert "2026-12-22" not in json.dumps(chat.prompts[:2])
    assert "2026-12-22" in json.dumps(chat.prompts[2])
    assert not any(k in json.dumps(chat.prompts) for k in ("session_id", "booking_id", "expected", "approval_key"))


def test_changed_revision_or_wrong_task_cannot_obtain_approval(tmp_path):
    item = cases()[0]
    scenario = build(item, tmp_path)
    rt = Runtime(tmp_path / "db", scenario.app)
    pending = rt.start("x", scenario.facts)["approval"]
    for change in ({"revision": 7}, {"visit": "unauthorized"}, {"target": "7C"}):
        args = {**pending["arguments"], **change}
        assert not scenario.app.tools["move_visit"].accepts(args, scenario.facts)
        assert not scenario.approve({**pending, "arguments": args})

import hashlib
import json

import pytest

from echorail.context import build_context, estimate


def test_structured_preserves_facts_at_same_budget_as_recent_window():
    facts = {"required": "REQ-284", "target": "slot-2"}
    history = ["noise " * 70 for _ in range(8)]
    recent = build_context(facts, history, {}, 256, structured=False)
    projected = build_context(facts, history, {}, 256)
    assert recent["facts"] == {}
    assert projected["facts"] == facts
    assert projected["history"] == history[-1:]
    assert estimate(projected) < estimate(recent) <= 256


@pytest.mark.parametrize("structured", [False, True])
def test_roles_filter_private_notes_before_windowing_and_copy_inputs(structured):
    facts = {"request": {"id": "req"}}
    history = [
        {"role": "other", "text": "PRIVATE"},
        "shared",
        {"role": "billing", "text": "verified", "kind": "memory"},
        {"role": "other", "text": "PRIVATE" * 300},
    ]
    results = {"lookup": {"items": ["a"]}}
    handoff = {"args": ["row-1"]}
    projection = build_context(facts, history, results, 80, structured=structured,
                               role="billing", handoff=handoff)
    assert projection["history"] == ["shared", "verified"]
    assert projection["handoff"] == handoff
    assert projection["role"] == "billing"
    assert build_context({}, history, {}, 80, structured=structured)["history"] == ["shared"]
    projection["facts"]["request"].clear()
    projection["results"]["lookup"]["items"].clear()
    projection["handoff"]["args"].clear()
    assert facts["request"]["id"] == "req"
    assert results["lookup"]["items"] == ["a"]
    assert handoff["args"] == ["row-1"]


def test_recent_turns_and_memory_share_budget_with_unused_capacity_redistributed():
    memory = {"role": "r", "text": "m" * 40, "kind": "memory"}
    turns = [letter * 40 for letter in "abc"]
    expected = {"role": "r", "facts": {}, "results": {}, "history": [memory["text"], *turns[1:]]}
    budget = estimate(expected)
    assert build_context({}, [memory, *turns], {}, budget, role="r") == expected
    assert build_context({}, turns, {}, budget, role="r")["history"] == turns


def test_tool_pruning_retains_receipt_reference_and_short_fields_without_cutting_values():
    old = {"ok": True, "evidence": ["排班" * 100], "revision": 4}
    raw = json.dumps(old, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    results = {"first": old, "second": {"state": "ready", "id": "s" * 100}}
    ctx = build_context({"target": "A"}, ["shared"], results, 100)
    assert ctx["results"]["first"] == {"_result_sha256": digest, "ok": True, "revision": 4}
    assert ctx["results"]["second"] == results["second"]
    assert estimate(ctx) <= 100
    assert "evidence" in results["first"]
    assert build_context({}, [], results, 1024)["results"] == results
    with pytest.raises(ValueError, match="complete tool"):
        build_context({}, [], ctx["results"], 100)


@pytest.mark.parametrize("structured", [False, True])
def test_exact_utf8_budget_includes_escapes_handoff_and_envelope(structured):
    meta = {"target": "确认改期" * 12}
    history = ['quote "', "换行\n", "表情😀", "\\"]
    args = ({"request": "r"}, history, {"read": {"ok": True}})
    full = build_context(*args, 1000, structured=structured, handoff=meta)
    limit = estimate(full)
    assert build_context(*args, limit, structured=structured, handoff=meta) == full
    assert estimate(build_context(*args, limit - 1, structured=structured, handoff=meta)) < limit
    with pytest.raises(ValueError, match="budget"):
        build_context(*args, 30, structured=structured, handoff=meta)


def test_impossible_budget_or_invalid_scope_fails_closed():
    with pytest.raises(ValueError, match="budget"):
        build_context({"required": "r" * 2000}, [], {}, 128)
    with pytest.raises(ValueError, match="budget"):
        build_context({}, [], {"a": {"evidence": "x" * 1000}}, 24)
    for entry in [{"text": "missing role"}, {"role": "", "text": "empty role"}, 123]:
        with pytest.raises(ValueError, match="role-scoped"):
            build_context({}, [entry], {}, 80)

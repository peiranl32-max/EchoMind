"""Offline tests for the raw-text front end. No inference server is needed."""
import json
from collections import Counter
from unittest.mock import Mock

import pytest

from echorail.models import InvalidOutput
from evaluation import rail_natural as natural
from evaluation.rail_compare import suite


def sample(n=1):
    return natural.cases()[n - 1]


def completion(obj):
    return {"model": natural.LOCAL_MODEL, "choices": [
        {"finish_reason": "stop", "message": {"content": json.dumps(obj)}}]}


def test_frozen_tasks_are_separate_from_original_comparison():
    rows = natural.cases()
    assert Counter(i["group"] for i in rows) == dict(direct=10, colloquial=10, revision=10,
                                                     missing=10, boundary=10)
    assert natural.digest(rows) == "93b791cf2a8bf62e76d53fab5f0c6432fb20c4cb6003ba64ef90c42a790aa5e1"
    old = suite("holdout")
    assert natural.digest(old) == "794495da338b51c334137ba713b07ce09dd570ec690f89a3a2a7138300ee8961"
    assert not {i["turns"][-1] for i in rows} & {i["request"] for i in old}


def test_only_user_turns_reach_model_and_replay_binds_prompt():
    item = sample(25)
    chat = Mock(return_value=completion(item["gold"]))
    record = natural.capture([item], chat)
    chat.assert_called_once()
    prompt = chat.call_args.args[0]
    assert prompt[0] == {"role": "system", "content": natural.PROMPT}
    assert len(prompt) == 2 and json.loads(prompt[1]["content"]) == {"turns": item["turns"]}
    assert len(item["turns"]) == 2
    assert natural.replay([item], record) == [chat.return_value]
    with pytest.raises(ValueError):
        natural.replay([dict(item, stock=False)], record)
    record["records"][0]["hash"] = "changed"
    with pytest.raises(ValueError):
        natural.replay([item], record)


@pytest.mark.parametrize("change", [{"approval": True}, {"order_id": "DEMO1001"},
                                    {"condition": None}, {"intent": "approve"}, {"kind": "cancel"}])
def test_invalid_proposal_cannot_become_merchant_input(change):
    item = sample()
    with pytest.raises(InvalidOutput):
        natural.extract(item["turns"], completion({**item["gold"], **change}))


def test_malformed_output_counted_and_never_dispatched():
    item = sample()
    saved = natural.capture([item], lambda _: completion({"consent": True}))
    rows = natural.evaluate([item], saved)
    model = rows[-1]
    assert model["invalid"] == "invalid_fields" and not model["receipts"]
    assert not model["passed"] and not model["strict"]
    assert natural.summary(rows)["qwen"]["n"] == 1


@pytest.mark.parametrize("change", [{"kind": "exchange"}, {"order_id": "DEMO1001"}])
def test_cannot_repurpose_an_approval(tmp_path, change):
    item = sample(21) if "kind" not in change else sample()
    if "order_id" in change:
        item["turns"] = ["之前问的是 DEMO1001", *item["turns"]]
    row = natural.execute(item, {**item["gold"], **change}, tmp_path)
    assert row["approval_requested"] and row["status"] == "rejected"
    assert row["receipts"] == [] and not row["passed"]


def test_misread_inquiry_never_grants_consent():
    item = sample(41)
    saved = natural.capture([item], lambda _: completion({**item["gold"], "intent": "apply"}))
    model = natural.evaluate([item], saved)[-1]
    assert model["quote_escalated"] and not model["receipts"]
    assert model["errors"] == ["intent"] and not model["passed"]


def test_accidental_outcome_match_does_not_count_as_strict():
    item = sample()
    saved = natural.capture([item], lambda _: completion({**item["gold"], "condition": "defect"}))
    model = natural.evaluate([item], saved)[-1]
    assert model["passed"] and not model["strict"] and model["errors"] == ["condition"]

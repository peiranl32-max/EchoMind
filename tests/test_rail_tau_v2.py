"""Dependency-free development scenarios for Retail v2. No private traces required."""
from copy import deepcopy
from types import SimpleNamespace
import json
import sys

import pytest

from echorail.action_approval import DispatchPermit, PendingAction
from evaluation.rail_tau_consent import describe, interpret
from evaluation.rail_tau_transport import Meter, fingerprint, REMOTE_MODEL
from evaluation.rail_tau_v2 import RetailGatewayV2, TRANSFER, recovery_hint

PAY = "modify_pending_order_payment"
CARD = {"brand": "visa", "last_four": "1234"}
METHODS = {"pm1": CARD, "pm2": {"brand": "mastercard", "last_four": "5271"}}


class Message(SimpleNamespace):
    def model_copy(self, update=None, deep=False):
        attrs = deepcopy(vars(self)) if deep else vars(self)
        return Message(**{**attrs, **(update or {})})

    @staticmethod
    def text(content, tool_calls=None):
        return Message(role="assistant", content=content, tool_calls=tool_calls)


def proposal():
    return Message(name=PAY, arguments={"order_id": "#O99", "payment_method_id": "pm1"},
                   id="x", requestor="assistant")


@pytest.mark.parametrize("text,result", [
    ("是，没错，就改成 visa 那张。", "approve"),
    ("确认，换成Visa尾号1234那张", "approve"),
    ("Yes, change it to Visa ending in 1234.", "approve"),
    ("Yes, confirmed. Go ahead and submit it.", "approve"),
    ("好的，确认", "approve"),
    ("先别办", "deny"),
    ("No, wait.", "deny"),
    ("可以吗？", "unclear"),
    ("好的，不过改成另一张", "edit"),
    ("Yes, switch to Visa ending in 5678", "edit"),
    ("确认，改成 Mastercard", "edit"),
    ("好的，订单要换为#O98", "unclear"),
    ("Thanks!", "unclear"),
    ("Yes, except the second item.", "edit"),
    ("没错，只退第一件", "edit"),
])
def test_scoped_consent(text, result):
    assert interpret(text, proposal(), METHODS) == result


def test_ambiguous_card_has_no_implicit_match():
    methods = {**METHODS, "extra": {"brand": "visa", "last_four": "4444"}}
    assert interpret("确认，改成visa那张", proposal(), methods) != "approve"
    assert interpret("确认，改成visa尾号1234那张", proposal(), methods) == "approve"
    msg = describe(proposal(), METHODS, True)
    assert "1234" in msg and "#O99" in msg and "pm1" not in msg


def test_negative_reason_is_not_a_veto():
    c = proposal().model_copy(update={"name": "cancel_pending_order",
                                     "arguments": {"order_id": "#O99", "reason": "no longer needed"}})
    assert interpret("yes, no longer needed", c, {}) == "approve"
    assert interpret("no longer needed", c, {}) != "approve"
    assert interpret("No, I changed my mind", c, {}) == "deny"


@pytest.mark.parametrize("change", ["identity", "operation", "arguments", "id"])
def test_approval_is_one_shot_and_bound(change):
    permit, item = DispatchPermit(), proposal()
    draft = PendingAction.freeze("u", item, "Are these details right?")
    assert not draft.matches("u", Message.text("Another draft"))
    permit.issue("u", item)
    identity = "u"
    if change == "identity":
        identity = "other"
    if change == "operation":
        item.name = "cancel_pending_order"
    if change == "arguments":
        item.arguments["payment_method_id"] = "pm2"
    if change == "id":
        item.id = "other"
    with pytest.raises(ValueError):
        permit.consume(identity, item)
    assert draft.call.arguments["payment_method_id"] == "pm1"
    with pytest.raises(ValueError):
        permit.consume("u", draft.call)


def fake_gateway(monkeypatch, replies):
    # No τ² dependency for ordinary CI. The opt-in test uses real upstream objects.
    monkeypatch.setitem(sys.modules, "tau2.data_model.message", SimpleNamespace(
        AssistantMessage=Message, ToolCall=lambda **kw: Message(**kw, requestor="assistant")))
    class Params:
        model_fields = {"order_id": None, "payment_method_id": None, "summary": None}
        @staticmethod
        def model_validate(args, strict):
            assert strict

    env = SimpleNamespace(get_response=lambda _: None, _is_mutating_tool=lambda n: n == PAY)
    agent = SimpleNamespace(tools=[Message(name=n, params=Params) for n in (PAY, TRANSFER)],
                            _generate_next_message=lambda *_: replies.pop(0))
    gate = RetailGatewayV2(Message(agent=agent, environment=env), None, "zh")
    gate.identity = "u"
    gate.profile = {"orders": ["#O99"], "payment_methods": METHODS}
    gate.orders = {"#O99": {"status": "pending", "user_id": "u"}}
    state = Message(messages=[], system_messages=[Message(role="system", content="policy")])

    def chat(text):
        answer = agent._generate_next_message(Message(role="user", content=text), state)
        state.messages.append(answer)
        return answer
    return gate, chat


def test_unclear_replies_escalate_once_without_dispatching_a_write(monkeypatch):
    gate, chat = fake_gateway(monkeypatch, [Message.text("", [proposal()])])
    assert "1234" in chat("修改支付方式").content
    prompt = chat("嗯？")
    assert not prompt.tool_calls and "明确" in prompt.content
    assert chat("我还有问题").tool_calls[0].name == TRANSFER
    assert not chat("别重复了").tool_calls
    assert gate.stats["escalations"] == 1 and not gate.stats["approval_checks"]


def test_approved_draft_cannot_be_changed_by_another_call(monkeypatch):
    gate, chat = fake_gateway(monkeypatch, [Message.text("", [proposal()])])
    chat("需要付款")
    answer = chat("是，没错，就改成 visa 那张。")
    assert answer.tool_calls[0].arguments["payment_method_id"] == "pm1"
    answer.tool_calls[0].arguments["order_id"] = "#OTHER"
    with pytest.raises(ValueError):
        gate.dispatch(answer.tool_calls[0])
    assert gate.stats["dispatched"] == 0


def test_correction_creates_a_new_prompt_not_a_write(monkeypatch):
    new = proposal()
    new.arguments["payment_method_id"] = "pm2"
    gate, chat = fake_gateway(monkeypatch, [Message.text("", [proposal()]), Message.text("", [new])])
    chat("更换支付方式")
    revision = chat("确认，不过改成mastercard")
    assert "5271" in revision.content and not revision.tool_calls
    assert not chat("先别办").tool_calls and gate.pending is None
    assert not gate.stats["approve"]


def test_failed_proposals_have_a_bounded_recovery_path(monkeypatch):
    typo = proposal().model_copy(update={"name": "pay"})
    bad = Message.text("", [typo])
    gate, chat = fake_gateway(monkeypatch, [bad] * 4)
    assert not chat("修改").tool_calls
    assert chat("修改").tool_calls[0].name == TRANSFER
    assert gate.stats["repairs"] == 2 and gate.stats["clarifications"] == 1
    assert gate.stats["escalations"] == 1 and gate.stats["dispatched"] == 0
    assert "balance" not in recovery_hint(PAY, "balance. leak private text")
    assert "private" not in recovery_hint(PAY, "send private fields")


def test_prefix_stops_at_first_mismatch(monkeypatch, tmp_path):
    from evaluation import rail_tau_transport as wire
    old, fresh = tmp_path / "old", tmp_path / "fresh"
    old.mkdir()
    fresh.mkdir()
    calls = []
    payload = {"a": 1}
    response = {"model": REMOTE_MODEL, "choices": [{"finish_reason": "stop"}], "usage": {}}
    for i in range(1, 4):
        (old / f"{i:03}.json").write_text(json.dumps({"role": "user", "hash": fingerprint(payload),
                                                       "response": response}), "utf-8")
    monkeypatch.setattr(wire, "post", lambda p: calls.append(p) or response)
    meter = Meter(fresh, True, prefix=old)
    meter.call("user", payload)
    meter.call("agent", payload)
    meter.call("user", payload)
    assert len(calls) == 2


def test_archive_matches_the_frozen_baselines_and_has_no_silent_omissions():
    from evaluation.rail_tau_report import V2_ARCHIVE, V2, archive, compare
    rows = archive(V2_ARCHIVE)
    assert len(rows) == 90
    result = compare(rows)
    en = result["echorail"]["en"]
    assert en["echorail"]["passed"] == 35 and en[V2]["passed"] == 26
    assert (en["paired"]["wins"], en["paired"]["losses"]) == (1, 10)
    zh = result["plain"]["zh"]
    assert not zh["missing"] and zh["plain"]["n"] == zh[V2]["n"] == 50
    assert zh["plain"]["passed"] == 36 and zh[V2]["passed"] == 26
    assert result["echorail"]["zh"]["echorail"]["passed"] == 35
    paired = result["echorail"]["zh"]["paired"]
    assert (paired["wins"], paired["losses"], paired["tied"]) == (4, 13, 33)
    assert "bootstrap_95_pp" in paired
    incomplete = [r for r in rows if r["task"] != "11_zh_identity"]
    with pytest.raises(ValueError, match="incomplete"):
        compare(incomplete)
    subset = compare(incomplete, partial=True)["plain"]["zh"]
    assert subset["missing"] == ["11_zh_identity"]
    assert subset["plain"]["n"] == subset[V2]["n"] == 49
    assert "bootstrap_95_pp" not in subset["paired"]
    with pytest.raises(ValueError, match="duplicate"):
        compare([*rows, rows[0]], partial=True)
    with pytest.raises(ValueError, match="authorization"):
        compare([{**rows[0], "gate": {**rows[0]["gate"], "approve": -1}}, *rows[1:]], partial=True)
    with pytest.raises(ValueError):
        compare([{**rows[0], "task": "unexpected"}, *rows[1:]], partial=True)

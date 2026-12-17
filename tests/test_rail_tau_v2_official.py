"""Optional live τ² tool tests with synthetic agent proposals. No network or test tasks."""
from types import SimpleNamespace

import pytest


def test_real_retail_draft_is_committed_once(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("tau2")
    from tau2.domains.retail.environment import get_environment
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
    from tau2.agent import llm_agent
    from evaluation.rail_tau_v2 import RetailGatewayV2
    env = get_environment()
    db = env.tools.db
    order = next(o for o in db.orders.values() if o.status == "pending" and len(db.users[o.user_id].orders) > 1)
    user = db.users[order.user_id]
    other = next(oid for oid in user.orders if oid != order.order_id)
    plan = [
        ("find_user_id_by_email", {"email": user.email}),
        ("get_user_details", {"user_id": user.user_id}),
        ("get_order_details", {"order_id": order.order_id}),
        ("cancel_order", {"order_id": order.order_id}),
        ("cancel_pending_order", {"order_id": order.order_id, "reason": "no longer needed"}),
    ]
    inputs = []

    def propose(**kwargs):
        inputs.append(kwargs["messages"])
        name, args = plan.pop(0)
        calls = [ToolCall(id=f"c{len(plan)}", name=name, arguments=args)]
        if name == "get_order_details":
            calls.append(ToolCall(id="second", name=name, arguments={"order_id": other}))
        return AssistantMessage.text("", tool_calls=calls)

    monkeypatch.setattr(llm_agent, "generate", propose)
    agent = llm_agent.LLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="offline")
    gate = RetailGatewayV2(SimpleNamespace(environment=env, agent=agent), tmp_path, "en")
    state = agent.get_init_state()
    msg = UserMessage(role="user", content="Please cancel my order.")
    for _ in range(4):
        answer, state = agent.generate_next_message(msg, state)
        assert len(answer.tool_calls) == 1
        msg = env.get_response(answer.tool_calls[0])
        assert not msg.error
    assert gate.stats["read_batches"] == 1 and len(gate.orders) == 2
    draft, state = agent.generate_next_message(msg, state)
    assert not draft.tool_calls and order.order_id in draft.content and order.status == "pending"
    assert len(inputs) == 5 and "Recovery" in inputs[-1][0].content
    assert gate.stats["repaired"] == 1 and len(state.messages) == 10
    answer, state = agent.generate_next_message(UserMessage(role="user", content="Yes, please."), state)
    action = answer.tool_calls[0]
    assert not env.get_response(action).error
    assert order.status == "cancelled" and gate.stats["approval_checks"] == 1
    with pytest.raises(ValueError, match="stale"):
        env.get_response(action)

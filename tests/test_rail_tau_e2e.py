"""These checks never import τ² or send requests."""
import json
from types import SimpleNamespace

import pytest

from evaluation import rail_tau_transport as wire
from evaluation.rail_tau_gateway import RetailGateway, confirmation
from evaluation.rail_tau_report import ARCHIVE, summarize, validate


def turn(role, content):
    return SimpleNamespace(role=role, content=content)


@pytest.mark.parametrize("question,answer,valid", [
    ("Shall I proceed?", "Yes, please.", True),
    ("Do you confirm?", "No, wait", False),
    ("请确认是否退回原卡", "好的，确认", True),
    ("请确认是否退回原卡", "先别，我还没决定", False),
    ("您的邮箱是什么", "好的", False),
])
def test_approval_needs_both_sides(question, answer, valid):
    assert confirmation([turn("assistant", question), turn("user", answer)]) is valid


def test_live_gate_enforces_identity_and_dispatches_once(tmp_path):
    class Message(SimpleNamespace):
        def model_copy(self, update):
            return Message(**{**vars(self), **update})

    reads, names = [], []
    lookup, write = "find_user_id_by_email", "modify_user_address"
    request = Message(name=lookup, requestor="assistant", arguments={"email": "a@example.test"})

    def generate(message, state):
        names.append({t.name for t in agent.tools})
        return Message(tool_calls=[request], content="")

    def respond(call):
        reads.append(call.name)
        return Message(content="user001", error=False)

    agent = SimpleNamespace(tools=[Message(name=lookup), Message(name=write)], _generate_next_message=generate)
    env = SimpleNamespace(get_response=respond, _is_mutating_tool=lambda n: n == write)
    gateway = RetailGateway(Message(agent=agent, environment=env), tmp_path, "en")
    propose = agent._generate_next_message
    state = Message(messages=[])
    propose(turn("user", "hello"), state)
    assert names[-1] == {lookup}
    env.get_response(request)
    request = Message(name=write, requestor="assistant", arguments={"user_id": "user001"})
    assert not propose(turn("user", "please change my address"), state).tool_calls
    assert reads == [lookup] and write not in names[-1]
    state.messages = [turn("assistant", "Confirm new address?")]
    yes = turn("user", "Yes.")
    request.arguments = {"user_id": "another-user"}
    assert not propose(yes, state).tool_calls
    request.arguments = {"user_id": "user001"}
    assert propose(yes, state).tool_calls
    env.get_response(request)
    assert reads == [lookup, write]
    assert gateway.stats["approval_checks"] == 1 and gateway.stats["dispatched"] == 2


def test_cache_is_bound_to_request_and_role(tmp_path, monkeypatch):
    monkeypatch.setattr(wire, "post", lambda p: pytest.fail("unexpected network call"))
    def query(role="agent", prompt="a"):
        return wire.Meter(tmp_path, False).call(role, {"message": prompt})
    with pytest.raises(wire.TransportError, match="offline_cache_miss"):
        query()
    data = {"choices": [{"finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 4}}
    (tmp_path / "001.json").write_text(json.dumps({"role": "agent", "hash": wire.fingerprint({"message": "a"}),
                                                  "response": data}), encoding="utf-8")
    assert query() == data
    with pytest.raises(wire.TransportError, match="cache_mismatch"):
        query("user")
    with pytest.raises(wire.TransportError, match="cache_mismatch"):
        query(prompt="b")


def test_paired_retail_archive():
    rows = [json.loads(line) for line in ARCHIVE.read_text("utf-8").splitlines()]
    assert len(rows) == 180
    report = summarize(rows)
    assert (report["en"]["plain"]["passed"], report["en"]["echorail"]["passed"]) == (33, 35)
    assert (report["en"]["paired"]["wins"], report["en"]["paired"]["losses"]) == (4, 2)
    assert report["zh"]["plain"]["n"] == report["zh"]["echorail"]["n"] == 50
    assert (report["zh"]["plain"]["passed"], report["zh"]["echorail"]["passed"]) == (36, 35)
    assert (report["zh"]["paired"]["wins"], report["zh"]["paired"]["losses"]) == (7, 8)
    assert all(report["zh"][arm]["chinese_dialogues"] == 50 for arm in ("plain", "echorail"))
    assert sum(stats.get("responses", 0) for r in rows for stats in r["usage"].values()) == 4113
    with pytest.raises(ValueError):
        validate(rows[:-1])
    with pytest.raises(ValueError):
        validate([*rows, rows[0]])
    with pytest.raises(ValueError):
        validate([{**rows[0], "task_sha": "wrong"}, *rows[1:]])
    with pytest.raises(ValueError, match="population"):
        validate([{**r, "task": "replacement"} if r["task"] == "5" else r for r in rows])

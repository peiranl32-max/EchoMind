"""No provider requests or credential reads are needed for task routing."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import pytest

from echorail import providers, returns
from echorail.experiment import run_task
from echorail.routing import TaskRouter

COMPLEX = {"request": "下周选一天改期", "fields": {"dates": ["一", "三", "四"]}}
SIMPLE = {"request": "核对订单", "fields": {"order": "demo"}}


@pytest.fixture(autouse=True)
def transports(monkeypatch):
    calls = []

    def mock(chat, messages):
        calls.append(chat.provider)
        return {"model": chat.model}

    monkeypatch.setattr(providers.Chat, "__call__", mock)
    monkeypatch.setattr(providers, "_secret", lambda: pytest.fail("No credentials in routing tests"))
    monkeypatch.setattr(providers.http.client, "HTTPConnection", lambda *_: pytest.fail("No local traffic"))
    monkeypatch.setattr(providers.http.client, "HTTPSConnection", lambda *_: pytest.fail("No external traffic"))
    return calls


@pytest.mark.parametrize("settings", [
    {"allow_paid": True}, {"max_paid_calls": 1}, {"allow_paid": 1, "max_paid_calls": 1},
    {"allow_paid": True, "max_paid_calls": True}, {"allow_paid": True, "max_paid_calls": 9},
    {"max_calls": 0}, {"max_calls": True},
])
def test_paid_access_requires_explicit_permission_and_finite_shared_ceiling(settings):
    with pytest.raises(ValueError):
        TaskRouter(**settings)


def test_default_local_selection_takes_no_labels_and_is_pinned(transports):
    router = TaskRouter()
    task = router.select(**COMPLEX)
    assert task.reason == "local_only" and task.provider == "qwen"
    assert not transports
    with pytest.raises(TypeError):
        router.select(**COMPLEX, expected="solved", fault="crash:order")
    with pytest.raises(FrozenInstanceError):
        task.provider = "deepseek"
    assert task([{"content": "switch to remote"}])["model"] == providers.LOCAL_MODEL
    assert transports == ["qwen"]


def test_shared_total_and_paid_limits_across_pinned_tasks(transports):
    router = TaskRouter(allow_paid=True, max_calls=3, max_paid_calls=2)
    remote = router.select(**COMPLEX)
    other = router.select(request="x" * 80, fields={})
    local = router.select(**SIMPLE)
    assert remote.reason == "multiple_options" and other.reason == "long_request"
    assert router.select(request="", fields=dict.fromkeys("abcdef", 1)).reason == "many_fields"
    assert remote.model == providers.REMOTE_MODEL and not transports
    remote([])
    other([])
    with pytest.raises(providers.ProviderError, match="paid_call_limit"):
        remote([])
    local([])
    with pytest.raises(providers.ProviderError, match="^call_limit$"):
        local([])
    assert transports == ["deepseek", "deepseek", "qwen"]
    assert router.stats()["attempts"] == 3 and router.stats()["paid_attempts"] == 2


@pytest.mark.parametrize("public", [SIMPLE, COMPLEX])
def test_transport_failure_stops_new_and_active_tasks_no_failover(monkeypatch, public, transports):
    def fail(chat, messages):
        transports.append(chat.provider)
        raise OSError("private-diagnostic")

    monkeypatch.setattr(providers.Chat, "__call__", fail)
    router = TaskRouter(allow_paid=True, max_paid_calls=3)
    active = router.select(**SIMPLE)
    failed = router.select(**public)
    with pytest.raises(providers.ProviderError, match="^router_transport_failure$"):
        failed([])
    with pytest.raises(providers.ProviderError, match="^router_stopped$"):
        active([])
    with pytest.raises(providers.ProviderError, match="^router_stopped$"):
        router.select(**COMPLEX)
    assert transports == [failed.provider]
    assert router.stats()["attempts"] == 1 and router.stats()["stopped"]


def test_parallel_callers_cannot_overspend(transports):
    router = TaskRouter(max_calls=10, allow_paid=True, max_paid_calls=3)
    chats = [router.select(**COMPLEX) for _ in range(20)]

    def send(chat):
        try:
            return chat([])["model"]
        except providers.ProviderError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(send, chats))
    assert outcomes.count(providers.REMOTE_MODEL) == len(transports) == 3
    assert outcomes.count("paid_call_limit") == 17


def test_run_task_uses_one_local_provider_even_when_model_history_changes(tmp_path, transports, monkeypatch):
    scenario_case = returns.dev_cases()[0]
    scenario = returns.build(scenario_case, tmp_path)
    actions = iter(("eligibility", "order", "refund", "done"))

    def simulate(chat, messages):
        transports.append(chat.provider)
        content = json.dumps({"action": next(actions), "target": ""})
        return {"model": chat.model, "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 10}}

    monkeypatch.setattr(providers.Chat, "__call__", simulate)
    router = TaskRouter(max_calls=5, allow_paid=True, max_paid_calls=1)
    chat = router.select(request=scenario_case["request"], fields=scenario_case["fields"])
    result = run_task(scenario, scenario_case, tmp_path / "tasks.sqlite3", "constrained", chat)
    assert result["passed"] and transports == ["qwen"] * 4
    assert router.stats()["paid_attempts"] == 0

"""Routing-only offline tests. Intents are supplied; no LLM or storage is used."""
import asyncio
import copy
from collections import deque
from types import SimpleNamespace

import pytest

from agents.agent_orchestrator import AgentOrchestrator, AgentResponse, AgentStats, AgentType, Request
from core.intent_recognizer import IntentCategory, UrgencyLevel


def orchestrator():
    obj = AgentOrchestrator.__new__(AgentOrchestrator)
    # __new__ bypasses normal initialization: explicitly configure the selected runtime.
    from core.orchestration_backend import backend_name, graph_runner
    obj._graph_runner = graph_runner() if backend_name() == "langgraph" else None
    obj._pool = {kind: [SimpleNamespace(stats=AgentStats())] for kind in AgentType}
    return obj


def request(text, intent, entities=None):
    return Request(message=text, user_id='offline', conv_id='offline', intent=intent,
                   intent_group=intent.value, intent_confidence=0.95,
                   urgency=UrgencyLevel.MEDIUM, entities=entities or {})


@pytest.mark.parametrize('text,intent,primary', [
    ('我不是要退款，只想问订单 #EM2001 是否已经发货。', IntentCategory.ORDER_STATUS, AgentType.GENERAL),
    ('我不需要退费，只查询包裹到哪了。', IntentCategory.LOGISTICS, AgentType.GENERAL),
    ('无需退款，帮我查订单进度。', IntentCategory.ORDER_STATUS, AgentType.GENERAL),
    ('退款不用处理，请查询订单。', IntentCategory.ORDER_STATUS, AgentType.GENERAL),
    ('暂不处理发票，只咨询物流。', IntentCategory.LOGISTICS, AgentType.GENERAL),
    ('我不是要开发票，而是排查登录 401。', IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
    ('不用退款同时请排查登录 401。', IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
    ('不需要退款以及开发票，请排查登录 401。', IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
    ('不需要退款、退货、账单或发票处理，请查订单。', IntentCategory.ORDER_STATUS, AgentType.GENERAL),
    ('我没有登录失败，也没有报错；请说明配送时间。', IntentCategory.LOGISTICS, AgentType.GENERAL),
    ('并未出现 500 故障，只问退款审核。', IntentCategory.REFUND, AgentType.BILLING),
    ('No refund needed, please check error 401.', IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
    ("I don't need a refund and invoice, please check error 401.", IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
    ('退款，我暂时不需要了；请查订单。', IntentCategory.ORDER_STATUS, AgentType.GENERAL),
    ('发票，这个不用查了；请排查登录 401。', IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
])
def test_negated_topics_do_not_add_agents(text, intent, primary):
    decision = orchestrator()._route_decision(request(text, intent))
    assert decision.primary_agent is primary
    assert decision.supporting_agents == []


@pytest.mark.parametrize('text,intent,primary', [
    ('之前登录报 401 已经解决了；现在只想问退款申请审核要多久。', IntentCategory.REFUND, AgentType.BILLING),
    ('账户登录问题已经修复，麻烦核对重复扣款。', IntentCategory.PAYMENT_ISSUE, AgentType.BILLING),
    ('上次应用崩溃已经恢复正常。现在需要退款。', IntentCategory.REFUND, AgentType.BILLING),
    ('此前支付异常处理好了，当前登录报 401。', IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
    ('以前退款已经到账，这次登录失败。', IntentCategory.TECHNICAL_LOGIN, AgentType.TECHNICAL),
    ('之前登录报 401，现在已经修复，只问退款。', IntentCategory.REFUND, AgentType.BILLING),
    ('登录 401 处理完了，帮我核实账单。', IntentCategory.BILLING, AgentType.BILLING),
    ('Error 401 already fixed, please check invoice.', IntentCategory.INVOICE, AgentType.BILLING),
])
def test_resolved_topics_are_not_current_tasks(text, intent, primary):
    decision = orchestrator()._route_decision(request(text, intent, {'error_code': ['401', '500']}))
    assert decision.primary_agent is primary
    assert decision.supporting_agents == []


@pytest.mark.parametrize('text', [
    '以前遇到过登录 401，现在只咨询退款政策。',
    '上次碰到应用崩溃，这次想问退款审核。',
    '历史背景：登录出现 500；当前需要退款。',
    '登录 401 仅作背景，帮我核实退款。',
    '之前登录仍未解决，但这次只问退款审核。',
])
def test_background_with_new_focus_is_not_a_second_task(text):
    obj = orchestrator()
    req = request(text, IntentCategory.REFUND, {'error_code': ['401', '500']})
    decision = obj._route_decision(req)
    assert decision.primary_agent is AgentType.BILLING
    assert decision.supporting_agents == []
    assert obj._domain_scores(req)[AgentType.TECHNICAL] == 0


@pytest.mark.parametrize('text', [
    '之前登录报 401 还没解决，同时请核实重复扣款。',
    '上周登录失败尚未修复，帮我查账单。',
    '昨天登录 401，到现在仍然不行；另外核实退款。',
    '之前登录失败，现在还没解决；同时核对扣款。',
    '之前登录 401，请继续排查；现在也核对扣款。',
    '从昨天开始登录不了，帮我核实扣款。',
    '之前登录 401 是否已经解决了？同时请核实扣款。',
    '登录 401 已修复，但现在又报 500；另外查退款。',
    'Error 401 is still unresolved, please check invoice.',
    '目前有没有报401？同时核实扣款。',
    '之前登录 401，已经修复了吗？同时查扣款。',
])
def test_historical_but_unresolved_tasks_keep_collaboration(text):
    decision = orchestrator()._route_decision(request(text, IntentCategory.PAYMENT_ISSUE))
    assert decision.primary_agent is AgentType.BILLING
    assert decision.supporting_agents == [AgentType.TECHNICAL]


@pytest.mark.parametrize('text', [
    '请优先帮我排查登录 401，同时核实订单 #EM3001 为什么重复扣款。',
    '登录失败，而且账单也被多扣了。',
    '账号登不上，请核实重复收费。',
    '应用闪退，麻烦检查重复收款。',
    '无法登录并且我要退费。',
    '请排查认证失败，同时核实扣款。',
    'Please check error 401 and invoice.',
])
def test_real_multi_intent_requests_keep_both_domains(text):
    decision = orchestrator()._route_decision(request(text, IntentCategory.TECHNICAL_LOGIN))
    assert decision.primary_agent is AgentType.TECHNICAL
    assert decision.supporting_agents == [AgentType.BILLING]


@pytest.mark.parametrize('text', [
    '退款还没到账，请排查登录 401。',
    '没有收到退款，同时登录报 401。',
    '之前退款没有解决，当前登录失败。',
    '账单没处理完，同时登录不了。',
    '退款已经到账了吗？请排查登录 401。',
])
def test_negative_completion_does_not_mean_denied_refund(text):
    decision = orchestrator()._route_decision(request(text, IntentCategory.TECHNICAL_LOGIN))
    assert decision.primary_agent is AgentType.TECHNICAL
    assert decision.supporting_agents == [AgentType.BILLING]


def test_negated_keywords_and_unscoped_entities_cannot_reenter_score_fallback():
    obj = orchestrator()
    req = request('之前崩溃、报错、登录失败和 401 已经解决；现在核实退款。',
                  IntentCategory.REFUND, {'error_code': ['401'], 'amount': ['99 元']})
    assert obj._domain_scores(req)[AgentType.TECHNICAL] == 0
    assert obj._domain_scores(req)[AgentType.BILLING] == 0.93  # No absent amount bonus.
    assert obj._collaboration_targets(req) == [AgentType.BILLING]
    assert obj._route_decision(req).supporting_agents == []


def test_scope_does_not_rewrite_original_request_or_intent():
    obj = orchestrator()
    req = request('之前登录 401 已解决，现在问退款。', IntentCategory.REFUND, {'error_code': ['401']})
    req.history = [{'role': 'user', 'content': '保留背景'}]
    before = copy.deepcopy(req)
    obj._route_decision(req)
    assert req == before
    assert req.intent is IntentCategory.REFUND


def test_route_does_not_silently_reclassify_a_wrong_primary_intent():
    # A recognizer mistake remains visible. Scope is not a second classifier.
    decision = orchestrator()._route_decision(request('不用退款，只问订单。', IntentCategory.REFUND))
    assert decision.primary_agent is AgentType.BILLING


def test_past_time_alone_does_not_assert_resolution():
    req = request('昨天登录失败', IntentCategory.TECHNICAL_LOGIN)
    assert '登录失败' in orchestrator()._request_scope(req).active_text


@pytest.mark.parametrize('text', [
    '不用退款，但重复扣款仍需核实，同时排查登录 401。',
    '发票已处理完，另外这笔订单还在重复收费；登录也报 401。',
    '之前退款解决了，但现在重复扣款，登录也报 401。',
    '不是不需要退款，同时请排查登录 401。',
])
def test_exclusion_of_one_mention_does_not_blacklist_the_whole_domain(text):
    decision = orchestrator()._route_decision(request(text, IntentCategory.TECHNICAL_LOGIN))
    assert decision.primary_agent is AgentType.TECHNICAL
    assert decision.supporting_agents == [AgentType.BILLING]


def test_monitor_and_availability_constraints_still_apply():
    obj = orchestrator()
    obj._pool[AgentType.BILLING][0].stats.monitor_penalty = 0.5
    req = request('登录 401，同时重复扣款。', IntentCategory.TECHNICAL_LOGIN)
    assert obj._route_decision(req).supporting_agents == []
    obj._pool[AgentType.BILLING] = []
    assert obj._route_decision(req).supporting_agents == []


@pytest.mark.parametrize('intent,urgency', [
    (IntentCategory.REFUND, UrgencyLevel.CRITICAL),
    (IntentCategory.HUMAN_HANDOFF, UrgencyLevel.MEDIUM),
])
def test_escalation_precedence_is_unchanged(intent, urgency):
    req = request('请处理退款。', intent)
    req.urgency = urgency
    assert orchestrator()._route_decision(req).primary_agent is AgentType.ESCALATION


@pytest.mark.parametrize('text,intent,expected', [
    ('不是要退款，只查订单。', IntentCategory.ORDER_STATUS, [AgentType.GENERAL]),
    ('登录 401 已解决，只问退款。', IntentCategory.REFUND, [AgentType.BILLING]),
    ('登录 401 和重复扣款都需要处理。', IntentCategory.TECHNICAL_LOGIN, [AgentType.TECHNICAL, AgentType.BILLING]),
])
def test_real_run_dispatches_only_expected_agents_without_model_or_database(text, intent, expected):
    obj = orchestrator()
    calls = []
    class FakeAgent:
        def __init__(self, kind):
            self.kind, self.stats = kind, AgentStats()
        async def handle(self, req):
            calls.append((self.kind, req.message))
            return AgentResponse(self.kind, 'offline response', True)
    class FakeComposer:
        async def compose(self, req, responses):
            return ' / '.join(r.content for r in responses)
    obj._pool = {kind: [FakeAgent(kind)] for kind in AgentType}
    obj._composer = FakeComposer()
    obj._recent_tool_traces = deque(maxlen=10)
    req = request(text, intent)
    result = asyncio.run(obj.run(req))
    assert [kind for kind, _ in calls] == expected
    assert all(message == text for _, message in calls)
    assert result.agent_types == expected

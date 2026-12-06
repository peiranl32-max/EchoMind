"""Real StateGraph tests, no external SDK, persistence or embedding services."""
import asyncio
import copy
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

import agents.agent_orchestrator as ao
from agents.agent_orchestrator import AgentOrchestrator, AgentResponse, AgentType, Request, RoutingDecision
from core.intent_recognizer import IntentCategory, UrgencyLevel
from test_billing_chat import chat_chain


def make(monkeypatch, backend):
    monkeypatch.setenv('ECHOMIND_ORCHESTRATOR_BACKEND', backend)
    monkeypatch.setattr(ao, 'AsyncAnthropic', lambda **kw: NS())
    o = AgentOrchestrator('offline-placeholder')
    o._intent_recognizer._embedding_enabled = False
    return o


def request(**kw):
    defaults = dict(message='退款审核多久', user_id='offline-u', conv_id='offline-c',
                    intent=IntentCategory.REFUND, intent_confidence=.95, request_id='offline-r')
    defaults.update(kw)
    return Request(**defaults)


def install(o, outcomes, calls):
    for kind in AgentType:
        async def handle(req, kind=kind):
            calls.append((kind.value, req.request_id))
            # Deliberately finish supporting before primary.
            if kind == AgentType.BILLING:
                await asyncio.sleep(.001)
            value = outcomes.get(kind, AgentResponse(kind, '离线回答', True))
            if isinstance(value, Exception):
                raise value
            return copy.deepcopy(value)
        o._pool[kind] = [NS(handle=handle, stats=NS(routing_score=lambda: 1, monitor_penalty=0), agent_type=kind)]


def normalized(result):
    value = asdict(result)
    value.pop('latency_ms')
    return value


@pytest.mark.parametrize('scenario', ['single', 'multi', 'fallback', 'truncated', 'protocol',
                                     'exception', 'partial', 'all-exceptions', 'clarify',
                                     'critical', 'unavailable', 'forced-single', 'multi-fallback'])
def test_native_graph_actual_behavior_parity(monkeypatch, scenario):
    results=[]; histories=[]
    for backend in ('native', 'langgraph'):
        o=make(monkeypatch, backend); calls=[]; outcomes={}
        req=request(); decision=None
        if scenario in ('multi','partial','all-exceptions','multi-fallback'):
            req.message='登录401无法解决，同时重复扣款请核实退款'
            decision=RoutingDecision(AgentType.BILLING,[AgentType.TECHNICAL], 'offline-multi', .9)
        if scenario=='forced-single': decision=RoutingDecision(AgentType.BILLING,[], 'forced',.9)
        if scenario in ('fallback','multi-fallback'): outcomes[AgentType.BILLING]=AgentResponse(AgentType.BILLING,'失败',False)
        if scenario=='truncated': outcomes[AgentType.BILLING]=AgentResponse(AgentType.BILLING,'部分',False,truncated=True,response_complete=False,stop_reason='max_tokens')
        if scenario=='protocol': outcomes[AgentType.BILLING]=AgentResponse(AgentType.BILLING,'协议错误',False,response_complete=False,generation_details=[{'output_validation':{'protocol_valid':False}}])
        if scenario in ('exception','all-exceptions'): outcomes[AgentType.BILLING]=RuntimeError('offline failed')
        if scenario in ('partial','all-exceptions'): outcomes[AgentType.TECHNICAL]=RuntimeError('offline failed')
        if scenario=='clarify': req=request(intent=IntentCategory.OTHER,intent_confidence=.1)
        if scenario=='critical': req.urgency=UrgencyLevel.CRITICAL
        install(o,outcomes,calls)
        if scenario=='unavailable': o._pool={kind:[] for kind in AgentType}
        async def compose(req, responses):
            from agents.agent_orchestrator import ComposedText
            calls.append(('composer', [r.agent_type.value for r in responses]))
            return ComposedText('|'.join(r.content for r in responses), True)
        o._composer.compose=compose
        if backend=='langgraph':
            async def forbidden(*a,**k): raise AssertionError('Native dispatch must not run')
            o._run_native=o._run_parallel_native=o._execute=forbidden
        try:
            result=asyncio.run(o.run_parallel(req,decision) if decision else o.run(req))
            results.append(normalized(result))
            assert len(o.get_recent_tool_traces())==1
        except RuntimeError as exc:
            assert scenario=='exception'
            results.append((type(exc).__name__,str(exc)))
            assert not o.get_recent_tool_traces()
        histories.append(calls)
    assert results[0]==results[1]
    assert histories[0]==histories[1]
    import json, os
    from pathlib import Path
    target=Path('/test-results')
    if target.is_dir():
        (target/f'parity-{os.getenv("TEST_VARIANT","local")}-{scenario}.json').write_text(
            json.dumps({'native': results[0], 'langgraph': results[1],
                        'calls_native': histories[0], 'calls_graph': histories[1]},
                       ensure_ascii=False, default=str, indent=2), encoding='utf-8')


@pytest.mark.parametrize('text,intent,expected', [
    ('我不是要退款，只想问订单 #EM2001 是否已经发货。',IntentCategory.ORDER_STATUS, []),
    ('登录401已经解决，现在只问退款审核多久',IntentCategory.REFUND, []),
    ('登录401仍未解决，同时核实重复扣款',IntentCategory.TECHNICAL_LOGIN,[AgentType.BILLING]),
])
def test_graph_preserves_scope_routing(monkeypatch,text,intent,expected):
    o=make(monkeypatch,'langgraph'); install(o,{},[])
    req=request(message=text,intent=intent)
    decision=o._route_decision(req)
    assert decision.supporting_agents==expected
    async def compose(req,responses):
        from agents.agent_orchestrator import ComposedText
        return ComposedText('离线协作答复',True)
    o._composer.compose=compose
    result=asyncio.run(o.run(req))
    assert result.supporting_agents==expected


def test_recognition_and_concurrent_requests_are_isolated(monkeypatch):
    o=make(monkeypatch,'langgraph'); calls=[]; install(o,{},calls)
    recognized=[]
    async def recognize(text,history):
        recognized.append(text)
        return NS(intent=IntentCategory.REFUND,intent_group='billing',urgency=UrgencyLevel.LOW,confidence=.95)
    o._intent_recognizer.recognize=recognize
    async def run():
        return await asyncio.gather(*(o.run(request(intent=None,request_id=f'r{i}',conv_id=f'c{i}')) for i in range(5)))
    results=asyncio.run(run())
    assert len(recognized)==5 and len(calls)==5
    assert {r.request_id for r in results}=={f'r{i}' for i in range(5)}
    assert len(o.get_recent_tool_traces())==5


def test_invalid_backend_fails_before_client_construction(monkeypatch):
    monkeypatch.setenv('ECHOMIND_ORCHESTRATOR_BACKEND','typo')
    with pytest.raises(ValueError,match='ECHOMIND_ORCHESTRATOR_BACKEND'):
        AgentOrchestrator('offline-placeholder')


def test_missing_optional_dependency_is_explicit(monkeypatch):
    import builtins
    from core.orchestration_backend import graph_runner
    original=builtins.__import__
    def importing(name,*a,**kw):
        if name=='agents.graph_orchestrator': raise ImportError('offline missing graph')
        return original(name,*a,**kw)
    monkeypatch.setattr(builtins,'__import__',importing)
    with pytest.raises(RuntimeError,match='requirements-agent-runtime.txt'):
        graph_runner()


@pytest.mark.parametrize('backend',['native','langgraph'])
def test_monitored_role_fallback_and_preidentified_intent(monkeypatch,backend):
    o=make(monkeypatch,backend); calls=[];install(o,{},calls)
    o._pool[AgentType.BILLING][0].stats.monitor_penalty=.9
    async def forbidden(*a,**k): raise AssertionError('Intent already supplied')
    o._intent_recognizer.recognize=forbidden
    result=asyncio.run(o.run(request()))
    assert result.agent_type==AgentType.GENERAL
    assert calls==[('general','offline-r')]


@pytest.fixture
def graph_chat(monkeypatch, request):
    monkeypatch.setenv('ECHOMIND_ORCHESTRATOR_BACKEND','langgraph')
    return request.getfixturevalue('chat_chain')


def test_graph_real_chat_uses_actual_field_tool_and_no_native_dispatch(graph_chat,monkeypatch):
    import api.main as api
    assert api._orchestrator._orchestration_backend=='langgraph'
    async def forbidden(*a,**kw): raise AssertionError('Native dispatch must not run')
    monkeypatch.setattr(api._orchestrator,'_run_native',forbidden)
    monkeypatch.setattr(api._orchestrator,'_execute',forbidden)
    send,*_=graph_chat
    async def scenario():
        await send('我想申请退款，需要提供什么信息？')
        await send('订单号是 #EM4001。')
        data, result=await send('支付金额是99元，支付渠道是支付宝。')
        assert data['missing_fields']==['date']
        assert 'check_billing_fields' in result['tools_used']
        assert len(api._orchestrator.get_recent_tool_traces())==3
    asyncio.run(scenario())

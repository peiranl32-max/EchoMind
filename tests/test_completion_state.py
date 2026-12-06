from offline_protocol import protocol_text
"""Completion propagation with fake SDK and storage; no live model/database."""
import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

from agents.agent_orchestrator import (
    AgentResponse, AgentType, BillingAgent, GeneralAgent, AgentOrchestrator,
    Request, ResponseComposer, RoutingDecision, TRUNCATION_NOTICE,
)
from core.intent_recognizer import IntentCategory, UrgencyLevel
from test_billing_chat import chat_chain
from test_evaluator import make_evaluator, response


class Client:
    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []
        self.messages = self
    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.outcomes)


def answer(stop='end_turn', text='完整答复', tools=False):
    content=[{'type':'text','text':protocol_text(text) if stop=='end_turn' else text}] if text else []
    if tools:
        content.append({'type':'tool_use','id':'t1','name':'check_billing_fields','input':{}})
    return NS(content=content, stop_reason=stop)


def req():
    return Request('退款政策是什么？', 'u', 'c', intent=IntentCategory.REFUND,
                   intent_group='billing', urgency=UrgencyLevel.LOW)


@pytest.mark.parametrize('role',[BillingAgent,GeneralAgent])
@pytest.mark.parametrize('stop',['end_turn','max_tokens'])
def test_agent_completion_and_stats(role,stop):
    client=Client(answer(stop)); agent=role(client,'offline')
    result=asyncio.run(agent.handle(req()))
    assert result.response_complete == (stop=='end_turn')
    assert result.success == (stop=='end_turn')
    assert result.truncated == (stop=='max_tokens')
    assert result.stop_reason==stop
    assert agent.stats.success == int(stop=='end_turn')
    assert len(client.calls)==1
    assert result.generation_details[0]['stop_reason']==stop
    assert (TRUNCATION_NOTICE in result.content)==result.truncated


def test_truncated_tool_request_never_executes_tool_or_second_call():
    client=Client(answer('max_tokens', '', True)); agent=BillingAgent(client,'offline')
    result=asyncio.run(agent.handle(req()))
    assert not result.success and result.truncated
    assert result.tools_used==result.tool_traces==[]
    assert result.content.startswith(TRUNCATION_NOTICE) and not result.response_complete
    assert len(client.calls)==1


def test_truncation_after_tool_preserves_executed_trace():
    client=Client(answer('tool_use','',True),answer('max_tokens','部分'))
    result=asyncio.run(BillingAgent(client,'offline').handle(req()))
    assert result.truncated and not result.response_complete
    assert result.tools_used==['check_billing_fields']
    assert len(result.tool_traces)==1 and result.tool_traces[0]['success']
    assert [d['stop_reason'] for d in result.generation_details]==['tool_use','max_tokens']
    assert len(client.calls)==2


def orch(monkeypatch,client):
    import agents.agent_orchestrator as ao
    monkeypatch.setattr(ao,'AsyncAnthropic',lambda **kw:client)
    result=AgentOrchestrator('offline-placeholder')
    result._intent_recognizer._embedding_enabled=False
    return result


def test_single_orchestrator_truncation_trace_no_fallback(monkeypatch):
    client=Client(answer('max_tokens','部分')); o=orch(monkeypatch,client)
    result=asyncio.run(o.run(req()))
    assert result.truncated and not result.response_complete
    assert result.agent_type==AgentType.BILLING
    assert len(client.calls)==1
    trace=o.get_tool_trace(result.request_id)
    assert trace['truncated'] and not trace['response_complete']
    assert trace['stop_reason']=='max_tokens' and trace['generation_details']
    json.dumps(asdict(result),default=str)


def test_monitor_fallback_general_keeps_truncation(monkeypatch):
    client=Client(answer('max_tokens','部分')); o=orch(monkeypatch,client)
    for agent in o._pool[AgentType.BILLING]:agent.stats.monitor_penalty=.9
    result=asyncio.run(o.run(req()))
    assert result.agent_type==AgentType.GENERAL and result.truncated
    assert 'monitor_fallback=[billing]' in result.routing_reason
    assert len(client.calls)==1


@pytest.mark.parametrize('partial_first',[False,True])
def test_partial_candidates_skip_composer_model(partial_first):
    partial=AgentResponse(AgentType.BILLING,'部分',False,response_complete=False,
                          truncated=True,stop_reason='max_tokens')
    normal=AgentResponse(AgentType.TECHNICAL,'技术答复',True)
    client=Client()
    candidates=[partial,normal] if partial_first else [normal,partial]
    result=asyncio.run(ResponseComposer(client,'offline').compose(req(),candidates))
    assert isinstance(result,str) and '部分' in result and '技术答复' in result
    assert not result.response_complete and result.truncated
    assert client.calls==[]


@pytest.mark.parametrize('stop',['end_turn','max_tokens'])
def test_composer_own_stop_reason(stop):
    client=Client(answer(stop,'合并文本'))
    candidates=[AgentResponse(AgentType.BILLING,'账单',True),AgentResponse(AgentType.TECHNICAL,'技术',True)]
    result=asyncio.run(ResponseComposer(client,'offline').compose(req(),candidates))
    assert result.response_complete==(stop=='end_turn')
    assert result.truncated==(stop=='max_tokens') and result.stop_reason==stop
    assert result.generation_details[-1]['stage']=='composer'
    assert len(client.calls)==1


def test_parallel_composer_truncation_reaches_result_and_trace(monkeypatch):
    # This unit test injects the native dispatcher; graph behavior is tested separately.
    monkeypatch.setenv("ECHOMIND_ORCHESTRATOR_BACKEND", "native")
    client=Client(answer('max_tokens','合并部分')); o=orch(monkeypatch,client)
    async def execute(request,kind):return AgentResponse(kind,'正常候选',True)
    monkeypatch.setattr(o,'_execute',execute)
    result=asyncio.run(o.run_parallel(req(),RoutingDecision(AgentType.BILLING,[AgentType.TECHNICAL])))
    assert result.truncated and not result.response_complete
    assert result.stop_reason=='max_tokens'
    assert o.get_tool_trace(result.request_id)['truncated']
    assert len(client.calls)==1


def test_api_partial_display_trace_no_profile_call(chat_chain,monkeypatch):
    import api.main as api
    _,memory,sdk,captured,_=chat_chain
    o=api._orchestrator
    async def create(**kwargs):return answer('max_tokens','部分')
    monkeypatch.setattr(sdk.messages,'create',create)
    profiles=[]
    async def profile(*args):profiles.append(args)
    monkeypatch.setattr(memory,'update_profile',profile)
    # recognition is deterministic here; avoid making it consume the partial fixture.
    async def recognize(*args,**kwargs):
        return NS(intent=IntentCategory.REFUND,intent_group='billing',urgency=UrgencyLevel.LOW,
                  confidence=.99,entities={},source_scores={})
    monkeypatch.setattr(o,'recognize_intent',recognize)
    async def send():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as client:
            response=await client.post('/chat',json={'message':'退款政策是什么？','user_id':'u','conv_id':'c'})
            assert response.status_code==200,response.text
            return response.json()
    result=asyncio.run(send())
    assert result['truncated'] and not result['response_complete']
    assert result['stop_reason']=='max_tokens' and result['response'].startswith(TRUNCATION_NOTICE)
    assert profiles==[]
    assert o.get_tool_trace(result['request_id'])['truncated']


def test_incomplete_report_fails_without_judge_or_baseline(make_evaluator):
    evaluator=make_evaluator([])
    async def run(request):
        return NS(response='部分',agent_type=AgentType.GENERAL,intent=None,
                  response_complete=False,truncated=True,stop_reason='max_tokens',generation_details=[])
    evaluator._orchestrator.run=run
    report=asyncio.run(evaluator.run(dialog_cases=[{'question':'退款？'}]))
    assert (report.total,report.valid_total,report.passed,report.error_count,report.incomplete_count)==(1,1,0,0,1)
    assert report.pass_rate==report.valid_pass_rate==0
    assert report.avg_scores=={} and report.results[0].metadata['judge_skipped']
    assert not evaluator._baseline_path.exists()
    assert evaluator._report_from_dict(asdict(report)).incomplete_count==1


def test_mixed_report_averages_only_complete_judged_answers(make_evaluator):
    evaluator=make_evaluator([response()]); calls=[]
    async def run(request):
        calls.append(request)
        return NS(response='回答',agent_type=AgentType.GENERAL,intent=None,
                  response_complete=len(calls)==1,truncated=len(calls)>1,stop_reason='max_tokens')
    evaluator._orchestrator.run=run
    report=asyncio.run(evaluator.run(dialog_cases=[{'turns':['一','二']}]))
    assert (report.passed,report.incomplete_count,report.valid_total,report.error_count)==(1,1,2,0)
    assert report.pass_rate==.5 and report.avg_scores['accuracy']==.9
    assert not evaluator._baseline_path.exists()


def test_single_composer_keeps_legacy_string_interface_and_no_model():
    client=Client()
    result=asyncio.run(ResponseComposer(client,'offline').compose(req(),[AgentResponse(AgentType.GENERAL,'原文本',True)]))
    assert isinstance(result,str) and result=='原文本'
    assert result.response_complete and not result.truncated and client.calls==[]


def test_true_provider_failure_still_uses_existing_general_fallback(monkeypatch):
    client=Client(answer()); o=orch(monkeypatch,client)
    billing=o._pool[AgentType.BILLING][0]
    async def fail(**kwargs):raise RuntimeError('offline provider failure')
    billing._client=NS(messages=NS(create=fail))
    result=asyncio.run(o.run(req()))
    assert result.agent_type==AgentType.GENERAL and result.response_complete
    assert len(client.calls)==1


def test_eval_api_serializes_incomplete_count_without_judge(make_evaluator,monkeypatch):
    import dotenv
    monkeypatch.setattr(dotenv,'load_dotenv',lambda *a,**kw:False)
    import api.main as api
    evaluator=make_evaluator([])
    async def run(request):
        return NS(response='部分',agent_type=AgentType.GENERAL,intent=None,response_complete=False,
                  truncated=True,stop_reason='max_tokens',generation_details=[])
    evaluator._orchestrator.run=run
    monkeypatch.setattr(api,'_evaluator',evaluator)
    async def send():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline',trust_env=False) as client:
            return await client.post('/eval/run',json={'intent_cases':[],'dialog_cases':[{'question':'退款？'}]})
    result=asyncio.run(send())
    assert result.status_code==200
    data=result.json()
    assert data['incomplete_count']==1 and data['passed']==0
    assert data['results'][0]['metadata']['stop_reason']=='max_tokens'
    assert not evaluator._baseline_path.exists()

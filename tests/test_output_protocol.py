"""Offline protocol boundaries and saved live response replay; never calls a provider."""
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agents.reply_sections import (PROTOCOL, PROTOCOL_FAILURE, OUTPUT_CONTRACT,
    render_reply, public_generation_details)
from agents.agent_orchestrator import (BillingAgent, GeneralAgent, TechnicalAgent,
    AgentResponse, AgentType, ResponseComposer, AgentOrchestrator, OrchestratorResult)
from test_reply_sections import req, source, payload
from test_billing_chat import chat_chain
from test_evaluator import make_evaluator
from offline_protocol import protocol_text

SAVED = json.loads((Path(__file__).parent/'fixtures/protocol/emclose-20261028-r1.json').read_text(encoding='utf-8'))['responses']


@pytest.mark.parametrize('wrapper', ['bare','json_fence','plain_fence','whitespace'])
def test_single_envelope_lossless_transport(wrapper):
    raw=payload()
    raw={'bare':raw,'json_fence':'```json\n'+raw+'\n```','plain_fence':'```\n'+raw+'\n```','whitespace':' \n'+raw+'\n '}[wrapper]
    text,status=render_reply(raw,source(),protocol_required=True)
    assert text=='针对所问说明。' and status['protocol_status']=='structured_valid'
    assert status['protocol_valid'] and PROTOCOL not in text


@pytest.mark.parametrize('raw,expected', [
    ('前文'*200+payload(), 'mixed_format'),
    (payload()+'\n不能丢失的后文','mixed_format'),
    (payload()+'\n'+payload(),'mixed_format'),
    ('正文\n```json\n'+payload()+'\n```','mixed_format'),
    ('{"format":"'+PROTOCOL+'","summary":','damaged_protocol'),
    ('```json\n{"format":"'+PROTOCOL+'"','damaged_protocol'),
    ('{"format":"unknown","summary":"x"}','damaged_protocol'),
    ('普通文本','missing_protocol'),
    ('{"format":"'+PROTOCOL+'","summary":"a","summary":"b"}','mixed_format'),
])
def test_invalid_format_rejected_whole_not_tail_repaired(raw,expected):
    text,status=render_reply(raw,source(),protocol_required=True)
    assert text==PROTOCOL_FAILURE and not status['protocol_valid']
    assert status['protocol_status']==expected and PROTOCOL not in text


@pytest.mark.parametrize('raw', [
    payload(policy_refs=['unknown']), payload(date_refs=[{}]),
    payload(case_refs=['invented']), payload(policy_refs='wrong'),
    json.dumps({'format':PROTOCOL,'summary':34}),
    json.dumps({'format':PROTOCOL,'summary':PROTOCOL}),
    json.dumps({'format':PROTOCOL,'summary':'safe','invented':'x'}),
])
def test_validation_failure_returns_no_partial_success(raw):
    text,status=render_reply(raw,source(),protocol_required=True)
    assert text==PROTOCOL_FAILURE and status['protocol_status']=='validation_failed'
    assert status['rejected_sections'] and not status['protocol_valid']


def test_legacy_is_compatible_only_without_internal_envelope():
    raw='普通旧版回答，{示例}。'
    assert render_reply(raw,source())[0]==raw
    assert render_reply(raw,source())[1]['protocol_status']=='legacy_plain'
    mixed='x'*300+payload()
    assert render_reply(mixed,source())[0]==PROTOCOL_FAILURE
    assert not render_reply(mixed,source())[1]['protocol_valid']
    assert render_reply(raw,source(),protocol_required=True)[1]['protocol_status']=='missing_protocol'
    assert '尽量用' not in OUTPUT_CONTRACT and '必须仅输出一个' in OUTPUT_CONTRACT


@pytest.mark.parametrize('row',SAVED,ids=lambda r:str(r['call_id'])+'-'+r['case_id'])
def test_saved_live_response_direct_replay(row):
    text,status=render_reply(row['text'],row['source'],row['stop_reason']=='max_tokens',protocol_required=True)
    assert PROTOCOL not in text and 'policy_refs' not in text
    if row['call_id']==62:
        assert status['protocol_status']=='structured_valid' and status['protocol_valid']
        assert '500' in text and '当前没有可确认订单异常条件成立' in text
    elif row['call_id']==64:
        assert not status['protocol_valid'] and row['stop_reason']=='max_tokens'
    else:
        assert status['protocol_status']=='mixed_format' and text==PROTOCOL_FAILURE


@pytest.mark.parametrize('row',SAVED,ids=lambda r:str(r['call_id'])+'-'+r['case_id'])
def test_saved_response_actual_agent_boundary(row,monkeypatch):
    import agents.agent_orchestrator as ao
    original=ao.response_inputs
    def inputs(*args,**kwargs):
        result=original(*args,**kwargs);result['reply_materials']=copy.deepcopy(row['source']);return result
    monkeypatch.setattr(ao,'response_inputs',inputs)
    calls=[]
    class SDK:
        async def create(self,**kwargs):
            calls.append(kwargs)
            return NS(content=[{'type':'text','text':row['text']}],stop_reason=row['stop_reason'])
    kind=TechnicalAgent if row['call_id']==64 else (GeneralAgent if row['case_id'] in ['EM-K08','EM-C11','EM-C14','EM-C04','PB05-HISTORY'] else BillingAgent)
    agent=kind(NS(messages=SDK()),'offline')
    if getattr(agent, '_executor_name', 'native') == 'langchain':
        # Supply the saved source fixture to the actual selected execution boundary.
        import agents.langchain_runtime as runtime
        monkeypatch.setattr(runtime, 'response_inputs', inputs)
    result=asyncio.run(agent.handle(req()))
    assert len(calls)==1 and result.response_complete==(row['call_id']==62)
    assert result.truncated==(row['stop_reason']=='max_tokens')
    assert result.stop_reason==row['stop_reason']
    assert result.generation_details[-1]['raw_response_text']==row['text']
    assert PROTOCOL not in result.content
    assert all('raw_response_text' not in d for d in public_generation_details(result.generation_details))


@pytest.mark.parametrize('raw,stop',[(payload(),'end_turn'),('```json\n'+payload()+'\n```','end_turn'),('正文'+payload(),'end_turn'),('{"format":"'+PROTOCOL+'"','max_tokens')])
def test_composer_own_format_state_does_not_trigger_recovery(raw,stop):
    calls=[]
    class SDK:
        async def create(self,**kw):calls.append(kw);return NS(content=[{'type':'text','text':raw}],stop_reason=stop)
    candidates=[AgentResponse(AgentType.BILLING,'普通候选',True),AgentResponse(AgentType.TECHNICAL,'技术候选',True)]
    result=asyncio.run(ResponseComposer(NS(messages=SDK()),'offline').compose(req(),candidates))
    assert len(calls)==1 and result.truncated==(stop=='max_tokens')
    assert result.response_complete==(raw.startswith('{') and stop=='end_turn' or raw.startswith('```json\n{') and stop=='end_turn')
    assert PROTOCOL not in result
    assert result.generation_details[-1]['raw_response_text']==raw


def test_invalid_candidate_stops_before_composer_and_keeps_raw():
    class SDK:
        async def create(self,**kw):raise AssertionError('no recovery model call')
    raw='不能丢失的正文'+payload()
    candidates=[AgentResponse(AgentType.BILLING,raw,True),AgentResponse(AgentType.TECHNICAL,'正常候选',True)]
    result=asyncio.run(ResponseComposer(NS(messages=SDK()),'offline').compose(req(),candidates))
    assert not result.response_complete and not result.truncated
    assert PROTOCOL not in result and '正常候选' in result
    assert result.generation_details[-1]['raw_response_text']==raw


@pytest.mark.parametrize('penalty',[0,.9])
def test_api_and_monitor_fallback_report_failure_without_second_call(chat_chain,monkeypatch,penalty):
    import api.main as api
    _,memory,sdk,_,_=chat_chain
    o=api._orchestrator
    o._pool[AgentType.BILLING][0].stats.monitor_penalty=penalty
    raw=SAVED[0]['text'];calls=[];profiles=[]
    async def create(**kw):calls.append(kw);return NS(content=[{'type':'text','text':raw}],stop_reason='end_turn')
    async def recognize(*a,**kw):
        from core.intent_recognizer import IntentCategory,UrgencyLevel
        return NS(intent=IntentCategory.REFUND,intent_group='billing',urgency=UrgencyLevel.LOW,confidence=.99,entities={},source_scores={})
    async def profile(*a,**kw):profiles.append(a)
    monkeypatch.setattr(sdk.messages,'create',create);monkeypatch.setattr(o,'recognize_intent',recognize);monkeypatch.setattr(memory,'update_profile',profile)
    async def send():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as c:
            response=await c.post('/chat',json={'message':'退款政策？','user_id':'u','conv_id':'protocol'})
        assert response.status_code==200
        await asyncio.sleep(0)
        return response.json()
    body=asyncio.run(send())
    assert body['primary_agent']==('general' if penalty else 'billing')
    assert body['protocol_status']=='mixed_format' and not body['response_complete']
    assert body['stop_reason']=='end_turn' and not body['truncated']
    assert body['response']==PROTOCOL_FAILURE and len(calls)==1 and not profiles
    assert 'raw_response_text' not in json.dumps(body)
    trace=o.get_tool_trace(body['request_id'])
    assert trace['protocol_status']=='mixed_format' and trace['generation_details'][-1]['raw_response_text']==raw


def test_evaluation_counts_protocol_separately_and_skips_judge(make_evaluator):
    evaluator=make_evaluator([])
    async def run(request):return NS(response=PROTOCOL_FAILURE,agent_type=AgentType.BILLING,intent=None,
        response_complete=False,truncated=False,stop_reason='end_turn',protocol_status='mixed_format',
        generation_details=[{'raw_response_text':'diagnostic','output_validation':{'protocol_status':'mixed_format'}}])
    evaluator._orchestrator.run=run
    report=asyncio.run(evaluator.run(dialog_cases=[{'question':'退款？'}]))
    assert report.incomplete_count==report.protocol_failure_count==1 and report.passed==0
    assert report.results[0].metadata['judge_skipped']
    assert report.results[0].metadata['protocol_status']=='mixed_format'
    assert not report.results[0].metadata['truncated']
    assert 'raw_response_text' not in json.dumps(report.results[0].metadata)
    assert not evaluator._baseline_path.exists()
    from dataclasses import asdict
    assert evaluator._report_from_dict(asdict(report)).protocol_failure_count==1


def test_final_boundary_catches_older_merge_leak(monkeypatch):
    import agents.agent_orchestrator as ao
    monkeypatch.setattr(ao,'AsyncAnthropic',lambda **kw:NS())
    o=AgentOrchestrator('offline-placeholder');o._intent_recognizer._embedding_enabled=False
    raw='早期调用方正文'+payload()
    result=OrchestratorResult('x',raw,AgentType.BILLING,None)
    o._record_tool_trace(result)
    assert result.response==PROTOCOL_FAILURE and not result.response_complete
    assert result.protocol_status=='mixed_format' and result.stop_reason is None
    assert o.get_tool_trace('x')['generation_details'][-1]['raw_response_text']==raw


@pytest.mark.parametrize('raw,expected', [('部分正文','truncated_text'), ('{"format":"'+PROTOCOL+'"','truncated_protocol')])
def test_cutoff_is_not_conflated_with_completed_malformed_output(raw,expected):
    text,status=render_reply(raw,source(),truncated=True,protocol_required=True)
    assert status['protocol_status']==expected and not status['protocol_valid']
    assert status['partial_protocol'] and PROTOCOL not in text


def test_composer_provider_exception_uses_safe_deterministic_candidates():
    calls=[]
    class SDK:
        async def create(self,**kw):calls.append(kw);raise RuntimeError('offline provider failure')
    candidates=[AgentResponse(AgentType.BILLING,'安全账单候选',True),AgentResponse(AgentType.TECHNICAL,'安全技术候选',True)]
    result=asyncio.run(ResponseComposer(NS(messages=SDK()),'offline').compose(req(),candidates))
    assert len(calls)==1 and '安全账单候选' in result and '安全技术候选' in result
    assert PROTOCOL not in result


def test_parallel_exception_merge_also_passes_final_boundary(monkeypatch):
    # This unit test injects the native dispatcher; graph behavior is tested separately.
    monkeypatch.setenv("ECHOMIND_ORCHESTRATOR_BACKEND", "native")
    import agents.agent_orchestrator as ao
    from agents.agent_orchestrator import RoutingDecision
    monkeypatch.setattr(ao,'AsyncAnthropic',lambda **kw:NS())
    o=AgentOrchestrator('offline-placeholder');o._intent_recognizer._embedding_enabled=False
    async def execute(request,kind):
        if kind==AgentType.TECHNICAL:raise RuntimeError('offline failure')
        return AgentResponse(kind,'前置正文'+payload(),True)
    monkeypatch.setattr(o,'_execute',execute)
    result=asyncio.run(o.run_parallel(req(),RoutingDecision(AgentType.BILLING,[AgentType.TECHNICAL])))
    assert result.response==PROTOCOL_FAILURE and not result.response_complete
    assert result.protocol_status=='mixed_format'
    assert o.get_tool_trace(result.request_id)['generation_details'][-1]['raw_response_text'].startswith('前置正文')

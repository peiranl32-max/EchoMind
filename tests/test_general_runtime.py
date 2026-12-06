"""Real create_agent/ToolNode migration tests with injected offline SDKs."""
import asyncio
import copy
import inspect
import json
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

from agents.agent_orchestrator import GeneralAgent, BillingAgent, TechnicalAgent, BaseAgent, Request, AgentType
from agents.assessment_basis import BusinessObservation
from agents.billing_fields import resolve_billing_fields
from agents.policy_evidence import POLICY_EVIDENCE_CONTRACT
from agents.tools import AgentToolSpec, build_shared_rag_tools
from core.intent_recognizer import IntentCategory
from core.langchain_backend import _plain
from core.skill_loader import SkillManager
from echomind_tools.tool_manager import ToolResult
from offline_protocol import protocol_text
from test_billing_chat import chat_chain


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import httpx
    def blocked(*args, **kwargs): raise AssertionError('HTTP forbidden in General runtime tests')
    monkeypatch.setattr(httpx.HTTPTransport,'handle_request',blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport,'handle_async_request',blocked)


class SDK:
    def __init__(self,*outcomes): self.messages=self;self.calls=[];self.outcomes=iter(outcomes)
    async def create(self,**kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        result=next(self.outcomes)
        if isinstance(result,Exception): raise result
        if callable(result):
            result=result(kwargs)
            if inspect.isawaitable(result): result=await result
        return result


def answer(text='答复',stop='end_turn',blocks=None):
    return NS(content=blocks if blocks is not None else [{'type':'text','text':protocol_text(text)}],stop_reason=stop)


def tool(name='inspect_request_context',args=None,call_id='call1',stop='tool_use'):
    return answer(stop=stop,blocks=[{'type':'tool_use','name':name,'input':{} if args is None else args,'id':call_id}])


def request(message='请说明退款审核时间',**kwargs):
    data={'message':message,'user_id':'offline-user','conv_id':'offline-conv',
          'intent':IntentCategory.OTHER,'intent_group':'other','request_id':'offline-request'}
    data.update(kwargs)
    return Request(**data)


def agent(monkeypatch,sdk,mode='langchain',**kwargs):
    monkeypatch.setenv('ECHOMIND_GENERAL_EXECUTOR',mode)
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND','native')
    return GeneralAgent(sdk,'offline',**kwargs)


def test_framework_owns_model_tool_loop_without_native_loop(monkeypatch):
    import agents.general_langchain as gl
    from langchain_core.tools import StructuredTool
    real_create=gl.create_agent;graphs=[];executions=[]
    def create(*args,**kwargs):
        graph=real_create(*args,**kwargs);graphs.append(graph);return graph
    original=StructuredTool._arun
    async def actual_tool(self,*args,**kwargs):
        executions.append(self.name)
        return await original(self,*args,**kwargs)
    async def forbidden(*args): raise AssertionError('native loop must not run')
    monkeypatch.setattr(gl,'create_agent',create)
    monkeypatch.setattr(StructuredTool,'_arun',actual_tool)
    monkeypatch.setattr(BaseAgent,'_call_llm',forbidden)
    sdk=SDK(tool(),answer())
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert result.success and len(sdk.calls)==2
    assert executions==['inspect_request_context']
    assert 'tools' in graphs[0].get_graph().nodes and 'model' in graphs[0].get_graph().nodes
    assert all(d['executor']=='langchain' for d in result.generation_details)


def test_exact_native_framework_sdk_payload_parity_with_skill_and_rag(monkeypatch,tmp_path):
    from pathlib import Path
    skills=SkillManager(str(Path(__file__).resolve().parents[1]/'skills'));skills.load()
    docs=[{'id':'offline-refund','title':'退款政策','source':'frozen-test',
           'content':'申请后1-3个工作日审核。审核通过后5-7个工作日原路退回。','score':.7,'metadata':{'chunk_index':0}}]
    class RAG:
        async def search_with_rewrite(self,*args,**kwargs): return ToolResult(True,docs,'knowledge_search')
    history=[{'role':'user','content':'订单号是 #EM4001。'},{'role':'assistant','content':'虚构订单 #FAKE999，余额退款。'}]
    req=request('订单 #EM4001，支付金额99元，支付渠道是支付宝；退款审核多久？',history=history,context='旧助手只是背景',
                billing_fields=resolve_billing_fields(history,'订单 #EM4001，支付金额99元，支付渠道是支付宝；退款审核多久？'))
    outcomes=[tool('search_knowledge_base',{'query':'退款审核','top_k':5}),answer()]
    payloads=[];results=[]
    for mode in ('native','langchain'):
        sdk=SDK(*outcomes);a=agent(monkeypatch,sdk,mode,skill_manager=skills)
        a.set_shared_tools(build_shared_rag_tools(RAG()))
        results.append(asyncio.run(a.handle(req)));payloads.append(_plain(sdk.calls))
    assert all(r.success for r in results)
    assert payloads[0]==payloads[1]  # All prompts, original tool schemas/results and shared input blocks.
    assert results[0].content==results[1].content
    for payload in payloads[1]:
        assert POLICY_EVIDENCE_CONTRACT in payload['system'] and '[动态 Skills]' in payload['system']
    assert results[0].reply_materials==results[1].reply_materials
    assert json.loads(payloads[1][1]['messages'][-1]['content'][0]['content'])['results']==docs
    (tmp_path/'general-runtime-parity.json').write_text(json.dumps({
        'fake_sdk':True,'model_requests':0,'native_payloads':payloads[0],
        'framework_payloads':payloads[1],'payloads_equal':payloads[0]==payloads[1],
        'native_response':results[0].content,'framework_response':results[1].content,
        'reply_materials_equal':results[0].reply_materials==results[1].reply_materials
    },ensure_ascii=False,indent=2),encoding='utf-8')


@pytest.mark.parametrize('args',[{}, {'x':42}, {'x':'ok','unexpected':1}])
def test_invalid_arguments_rejected_before_framework_tool_execution(monkeypatch,args):
    seen=[]
    spec=AgentToolSpec('probe','offline',{'type':'object','properties':{'x':{'type':'string'}},'required':['x'],'additionalProperties':False},lambda r,a:seen.append(a))
    sdk=SDK(tool('probe',args),answer());a=agent(monkeypatch,sdk);a.set_shared_tools({'probe':spec})
    result=asyncio.run(a.handle(request()))
    assert seen==[] and result.tool_traces[0]['success'] is False
    assert result.tools_used==[] and len(sdk.calls)==2
    assert json.loads(sdk.calls[1]['messages'][-1]['content'][0]['content'])['success'] is False


def test_unknown_tool_is_blocked_with_trace(monkeypatch):
    sdk=SDK(tool('delete_business_records'),answer())
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert result.tools_used==[] and not result.tool_traces[0]['success']
    assert '白名单' in result.tool_traces[0]['error']
    assert len(sdk.calls)==2


@pytest.mark.parametrize('outcome',[RuntimeError('offline SDK failure')])
def test_provider_error_does_not_retry_or_fall_back_to_native(monkeypatch,outcome):
    sdk=SDK(outcome)
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert not result.success and len(sdk.calls)==1


def test_automatic_langsmith_tracing_is_disabled_for_framework_run(monkeypatch):
    import langsmith
    sent=[]
    def record(*args,**kwargs): sent.append(1)
    monkeypatch.setenv('LANGSMITH_TRACING','true')
    monkeypatch.setenv('LANGCHAIN_TRACING_V2','true')
    monkeypatch.setattr(langsmith.Client,'create_run',record)
    monkeypatch.setattr(langsmith.Client,'update_run',record)
    sdk=SDK(tool(),answer())
    assert asyncio.run(agent(monkeypatch,sdk).handle(request())).success
    assert sent==[] and len(sdk.calls)==2


@pytest.mark.parametrize('raw',['普通文本','{"format":','前缀'+protocol_text('正文')])
def test_invalid_final_protocol_is_terminal_without_repair(monkeypatch,raw):
    sdk=SDK(answer(blocks=[{'type':'text','text':raw}]))
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert not result.response_complete and len(sdk.calls)==1
    assert result.generation_details[0]['raw_response_text']==raw


@pytest.mark.parametrize('with_tool',[False,True])
def test_truncation_never_executes_incomplete_tools_or_recovers(monkeypatch,with_tool):
    response=tool(stop='max_tokens') if with_tool else answer('未完成',stop='max_tokens')
    sdk=SDK(response)
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert result.truncated and not result.success
    assert result.tools_used==result.tool_traces==[] and len(sdk.calls)==1


def test_truncation_after_tool_keeps_trace(monkeypatch):
    sdk=SDK(tool(),answer('部分',stop='max_tokens'))
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert result.truncated and result.tools_used==['inspect_request_context']
    assert len(result.tool_traces)==1 and len(sdk.calls)==2


def test_three_model_turn_budget_matches_native_including_third_tools(monkeypatch):
    outputs=[tool(call_id=f'call{i}') for i in range(3)]
    results=[]
    for mode in ('native','langchain'):
        sdk=SDK(*outputs)
        results.append(asyncio.run(agent(monkeypatch,sdk,mode).handle(request())))
        assert len(sdk.calls)==3
    for result in results:
        assert not result.success
        assert result.tools_used==['inspect_request_context']*3
        assert len(result.tool_traces)==3


def test_repeated_tool_ids_in_different_turns_keep_native_behavior(monkeypatch):
    sdk=SDK(tool(call_id='same'),tool(call_id='same'),answer())
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert result.success and len(sdk.calls)==3
    assert result.tools_used==['inspect_request_context']*2


@pytest.mark.parametrize('raw_args',['not-an-object',[],None])
def test_malformed_raw_tool_input_is_not_normalized_to_executable_arguments(monkeypatch,raw_args):
    sdk=SDK(answer(stop='tool_use',blocks=[{'type':'tool_use','id':'bad','name':'inspect_request_context','input':raw_args}]))
    result=asyncio.run(agent(monkeypatch,sdk).handle(request()))
    assert not result.success and result.tools_used==[] and len(sdk.calls)==1


def test_handler_exception_returns_failure_without_implicit_tool_retry(monkeypatch):
    seen=[]
    def fail(req,args):
        seen.append(1)
        raise RuntimeError('offline tool failure')
    sdk=SDK(tool('failing'),answer())
    a=agent(monkeypatch,sdk);a.set_shared_tools({'failing':AgentToolSpec('failing','offline',{'type':'object','properties':{}},fail)})
    result=asyncio.run(a.handle(request()))
    assert len(seen)==1 and len(sdk.calls)==2
    assert not result.tool_traces[0]['success'] and result.tools_used==[]


def test_next_invocation_reloads_skill_and_tool_snapshot(monkeypatch):
    class Skills:
        version='skill-version-1'
        def prompt_for(self,*args): return self.version
    skills=Skills();sdk=SDK(answer(),answer())
    a=agent(monkeypatch,sdk,skill_manager=skills)
    def spec(name): return AgentToolSpec(name,'offline',{'type':'object','properties':{}},lambda r,a: {})
    a.set_shared_tools({'probe1':spec('probe1')})
    assert asyncio.run(a.handle(request())).success
    skills.version='skill-version-2'
    a.set_shared_tools({'probe2':spec('probe2')})
    assert asyncio.run(a.handle(request())).success
    assert 'skill-version-1' in sdk.calls[0]['system'] and 'skill-version-2' in sdk.calls[1]['system']
    assert 'probe1' in {t['name'] for t in sdk.calls[0]['tools']}
    assert 'probe1' not in {t['name'] for t in sdk.calls[1]['tools']}
    assert 'probe2' in {t['name'] for t in sdk.calls[1]['tools']}


def test_multiple_tools_keep_declaration_order_and_one_followup_model(monkeypatch):
    seen=[]
    def make(name):
        async def run(req,args):
            seen.append(name);await asyncio.sleep(0)
            return {'success':True,'name':name}
        return AgentToolSpec(name,'offline',{'type':'object','properties':{}},run)
    blocks=[{'type':'tool_use','id':name,'name':name,'input':{}} for name in ('first','second')]
    sdk=SDK(answer(stop='tool_use',blocks=blocks),answer())
    a=agent(monkeypatch,sdk);a.set_shared_tools({name:make(name) for name in ('first','second')})
    result=asyncio.run(a.handle(request()))
    assert seen==['first','second'] and result.tools_used==seen and len(sdk.calls)==2
    messages=sdk.calls[1]['messages'][-1]['content']
    assert [m['tool_use_id'] for m in messages if m['type']=='tool_result']==['first','second']
    assert messages[-1]['text'].startswith('[共享回答输入]')


@pytest.mark.parametrize('typed',[False,True])
def test_business_observation_requires_typed_tool_origin(monkeypatch,typed):
    req=request('订单 #EM4001 重复扣款')
    view=BusinessObservation('business_probe','offline-mock','evidence1',req.request_id,'EM4001','order_anomaly',True)
    async def run(r,args): return view if typed else view.tool_result()
    spec=AgentToolSpec('business_probe','offline',{'type':'object','properties':{}},run)
    sdk=SDK(tool('business_probe'),answer());a=agent(monkeypatch,sdk);a.set_shared_tools({'business_probe':spec})
    result=asyncio.run(a.handle(req))
    assert result.success
    assert result.assessment_basis['order_anomaly']['business_status']==('verified_abnormal' if typed else 'unverified')


def test_concurrent_requests_on_same_agent_do_not_share_messages_facts_or_traces(monkeypatch):
    class ConcurrentSDK:
        def __init__(self): self.messages=self
        async def create(self,**kwargs):
            last=kwargs['messages'][-1]['content']
            if isinstance(last,list):
                result=json.loads(last[0]['content'])
                return answer(result['marker'])
            marker='A' if 'marker-A' in last else 'B'
            await asyncio.sleep(.01 if marker=='A' else 0)
            return tool('echo',{'marker':marker},call_id='id-'+marker)
    async def handler(req,args): return {'marker':args['marker'],'request':req.message}
    a=agent(monkeypatch,ConcurrentSDK());a.set_shared_tools({'echo':AgentToolSpec('echo','offline',{'type':'object','properties':{'marker':{'type':'string'}},'required':['marker']},handler)})
    async def run(): return await asyncio.gather(a.handle(request('marker-A')),a.handle(request('marker-B')))
    first,second=asyncio.run(run())
    assert first.content=='A' and second.content=='B'
    assert first.tool_traces[0]['input']=={'marker':'A'}
    assert second.tool_traces[0]['input']=={'marker':'B'}
    assert a.stats.success==2


def test_general_only_switch_and_missing_runtime_fail_early(monkeypatch):
    import builtins
    original=builtins.__import__
    def unavailable(name,*args,**kwargs):
        if name.startswith(('agents.general_langchain','langchain.agents')): raise ImportError('offline missing runtime')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',unavailable)
    a=agent(monkeypatch,SDK(),mode='native')
    assert a._executor_name=='native'
    with pytest.raises(RuntimeError,match='requirements-agent-runtime'): agent(monkeypatch,SDK())
    monkeypatch.delenv('ECHOMIND_BILLING_EXECUTOR', raising=False)
    monkeypatch.delenv('ECHOMIND_TECHNICAL_EXECUTOR', raising=False)
    assert BillingAgent(SDK(),'offline')._executor_name == 'native'
    assert TechnicalAgent(SDK(),'offline')._executor_name == 'native'
    monkeypatch.setenv('ECHOMIND_GENERAL_EXECUTOR','invalid')
    with pytest.raises(ValueError): GeneralAgent(SDK(),'offline')


def test_actual_chat_monitor_fallback_uses_framework_general(chat_chain,monkeypatch):
    import api.main as api
    # Existing fixture built the agents; select through a fresh production constructor.
    old=api._orchestrator._pool[AgentType.GENERAL][0]
    general=agent(monkeypatch,old._client)
    general.set_shared_tools(api._orchestrator._shared_tools)
    api._orchestrator._pool[AgentType.GENERAL]=[general]
    for billing in api._orchestrator._pool[AgentType.BILLING]:billing.stats.monitor_penalty=.9
    async def send():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as client:
            response=await client.post('/chat',json={'user_id':'offline','conv_id':'c','message':'订单号是 #EM4001，支付金额99元，支付渠道是支付宝，退款还缺什么？'})
            assert response.status_code==200,response.text
            data=response.json()
            assert data['primary_agent']=='general' and 'monitor_fallback' in data['routing_reason']
            assert data['response_complete']
            assert all(d['executor']=='langchain' for d in data['generation_details'] if d['stage']=='agent')
        await asyncio.sleep(0)
    asyncio.run(send())

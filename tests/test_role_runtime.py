"""Billing/Technical migration through real create_agent and original tools."""
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agents.agent_orchestrator import (
    BaseAgent, BillingAgent, TechnicalAgent, GeneralAgent, AgentType, Request,
    build_shared_rag_tools,
)
from agents.billing_fields import resolve_billing_fields
from agents.tools import AgentToolSpec
from core.intent_recognizer import IntentCategory
from core.langchain_backend import _plain
from core.skill_loader import SkillManager
from echomind_tools.tool_manager import ToolResult
from test_general_runtime import SDK, answer, tool


ROLES=[BillingAgent,TechnicalAgent]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import httpx
    def blocked(*args,**kwargs): raise AssertionError('External HTTP forbidden in role-runtime tests')
    monkeypatch.setattr(httpx.HTTPTransport,'handle_request',blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport,'handle_async_request',blocked)


def make(monkeypatch,cls,sdk,mode='langchain',**kwargs):
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND','native')
    monkeypatch.setenv(f'ECHOMIND_{cls.agent_type.value.upper()}_EXECUTOR',mode)
    return cls(sdk,'offline',**kwargs)


def req(cls):
    history=[{'role':'user','content':'订单号是 #EM4001。'},
             {'role':'assistant','content':'助手虚构：金额888元、余额、订单#WRONG999。'}]
    text='支付金额是99元，支付渠道是支付宝；退款审核要多久？' if cls is BillingAgent else '登录报401，请帮我排查。'
    return Request(text,'offline-user','offline-conv',history=history,context='非事实的助手背景',
                   entities={'error_code':['401']} if cls is TechnicalAgent else {},
                   billing_fields=resolve_billing_fields(history,text),
                   intent=IntentCategory.REFUND if cls is BillingAgent else IntentCategory.TECHNICAL_LOGIN,
                   intent_group=cls.agent_type.value,request_id='offline-request')


def role_tool(cls,call_id='c1',stop='tool_use'):
    return tool('check_billing_fields' if cls is BillingAgent else 'lookup_error_code',
                {} if cls is BillingAgent else {'error_code':'401'},call_id=call_id,stop=stop)


@pytest.mark.parametrize('cls',ROLES)
def test_real_framework_executes_role_tool_without_native_loop(monkeypatch,cls):
    import agents.langchain_runtime as runtime
    from langchain_core.tools import StructuredTool
    graphs=[];executed=[];original_create=runtime.create_agent;original_tool=StructuredTool._arun
    def create(*args,**kwargs):
        graph=original_create(*args,**kwargs);graphs.append(graph);return graph
    async def actual_tool(self,*args,**kwargs):
        executed.append(self.name);return await original_tool(self,*args,**kwargs)
    async def no_native(*args): raise AssertionError('Native loop cannot run')
    monkeypatch.setattr(runtime,'create_agent',create)
    monkeypatch.setattr(StructuredTool,'_arun',actual_tool)
    monkeypatch.setattr(BaseAgent,'_call_llm',no_native)
    sdk=SDK(role_tool(cls),answer())
    result=asyncio.run(make(monkeypatch,cls,sdk).handle(req(cls)))
    expected='check_billing_fields' if cls is BillingAgent else 'lookup_error_code'
    assert result.success and executed==[expected] and len(sdk.calls)==2
    assert {'model','tools'} <= graphs[0].get_graph().nodes.keys()
    assert all(d['agent_type']==cls.agent_type.value and d['executor']=='langchain' for d in result.generation_details)
    assert result.tool_traces[0]['agent_type']==cls.agent_type.value


@pytest.mark.parametrize('cls',ROLES)
def test_native_framework_payload_field_and_rag_parity(monkeypatch,cls,tmp_path):
    skills=SkillManager(str(Path(__file__).resolve().parents[1]/'skills'));skills.load()
    docs=[{'id':'offline-'+cls.agent_type.value,'title':'离线资料','source':'offline-fixture',
           'content':'退款申请后1-3个工作日审核。' if cls is BillingAgent else '401表示身份验证失败。',
           'score':.7,'chunk':0}]
    class RAG:
        async def search_with_rewrite(self,*args,**kwargs):return ToolResult(True,docs,'knowledge_search')
    blocks=role_tool(cls).content+[{'type':'tool_use','id':'rag','name':'search_knowledge_base','input':{'query':'固定查询'}}]
    payloads=[];results=[]
    for mode in ('native','langchain'):
        sdk=SDK(answer(stop='tool_use',blocks=blocks),answer())
        a=make(monkeypatch,cls,sdk,mode,skill_manager=skills);a.set_shared_tools(build_shared_rag_tools(RAG()))
        result=asyncio.run(a.handle(req(cls)))
        assert result.success and len(sdk.calls)==2
        payloads.append(_plain(sdk.calls));results.append(result)
    assert payloads[0]==payloads[1]
    assert results[0].reply_materials==results[1].reply_materials
    assert results[0].content==results[1].content
    assert '[动态 Skills]' in payloads[1][0]['system']
    assert [r['tool_name'] for r in results[1].tool_traces]==[blocks[0]['name'],'search_knowledge_base']
    packet=json.loads(payloads[1][1]['messages'][-1]['content'][-1]['text'].split('\n',1)[1])
    assert packet['field_availability']['order_id']['values'][0]['value']=='EM4001'
    if cls is BillingAgent:
        assert packet['field_availability']['amount']['values'][0]['value']=='99 CNY'
        actual=json.loads(payloads[1][1]['messages'][-1]['content'][0]['content'])
        assert actual['missing_fields']==['date']
    (tmp_path/'role-runtime-parity.json').write_text(json.dumps({'role':cls.agent_type.value,
        'fake_sdk':True,'model_requests':0,'native':payloads[0],'langchain':payloads[1],
        'payloads_equal':True,'reply_materials_equal':True},ensure_ascii=False,indent=2),encoding='utf-8')


@pytest.mark.parametrize('cls',ROLES)
@pytest.mark.parametrize('args',[{}, {'x':42}, {'x':'valid','extra':1}])
def test_argument_guard_before_role_tool_execution(monkeypatch,cls,args):
    seen=[]
    spec=AgentToolSpec('probe','offline',{'type':'object','properties':{'x':{'type':'string'}},'required':['x'],'additionalProperties':False},lambda r,a:seen.append(a))
    sdk=SDK(tool('probe',args),answer());a=make(monkeypatch,cls,sdk);a.set_shared_tools({'probe':spec})
    result=asyncio.run(a.handle(req(cls)))
    assert seen==[] and result.tools_used==[] and not result.tool_traces[0]['success']
    assert len(sdk.calls)==2


@pytest.mark.parametrize('cls',ROLES)
def test_cross_role_tool_is_not_authorized(monkeypatch,cls):
    forbidden='lookup_error_code' if cls is BillingAgent else 'check_billing_fields'
    sdk=SDK(tool(forbidden,{'error_code':'401'} if cls is BillingAgent else {}),answer())
    result=asyncio.run(make(monkeypatch,cls,sdk).handle(req(cls)))
    assert result.tools_used==[] and not result.tool_traces[0]['success']
    assert cls.agent_type.value in result.tool_traces[0]['error'] and len(sdk.calls)==2


@pytest.mark.parametrize('cls',ROLES)
@pytest.mark.parametrize('after_tool',[False,True])
def test_truncation_stops_without_tool_execution_or_continuation(monkeypatch,cls,after_tool):
    sdk=SDK(role_tool(cls),role_tool(cls,call_id='truncated',stop='max_tokens')) if after_tool else SDK(role_tool(cls,stop='max_tokens'))
    result=asyncio.run(make(monkeypatch,cls,sdk).handle(req(cls)))
    assert result.truncated and not result.response_complete
    assert len(sdk.calls)==(2 if after_tool else 1)
    assert len(result.tool_traces)==int(after_tool)


@pytest.mark.parametrize('cls',ROLES)
@pytest.mark.parametrize('raw',['普通文本','{"format":','前缀'+json.dumps({'format':'echomind.reply.v1','summary':'x'})])
def test_bad_output_is_terminal_without_repair(monkeypatch,cls,raw):
    sdk=SDK(answer(blocks=[{'type':'text','text':raw}]))
    result=asyncio.run(make(monkeypatch,cls,sdk).handle(req(cls)))
    assert not result.response_complete and len(sdk.calls)==1
    assert result.generation_details[0]['raw_response_text']==raw


@pytest.mark.parametrize('cls',ROLES)
def test_three_model_turn_budget_and_role_stats(monkeypatch,cls):
    sdk=SDK(*(role_tool(cls,call_id=str(i)) for i in range(3)))
    a=make(monkeypatch,cls,sdk)
    result=asyncio.run(a.handle(req(cls)))
    assert not result.success and len(sdk.calls)==3 and len(result.tool_traces)==3
    assert a.stats.total==1 and a.stats.success==0
    assert all(t['agent_type']==cls.agent_type.value for t in result.tool_traces)


@pytest.mark.parametrize('cls',ROLES)
def test_sdk_failure_does_not_retry_or_change_executor(monkeypatch,cls):
    sdk=SDK(RuntimeError('offline failure'))
    result=asyncio.run(make(monkeypatch,cls,sdk).handle(req(cls)))
    assert not result.success and len(sdk.calls)==1


@pytest.mark.parametrize('cls',ROLES)
def test_each_role_switch_is_independent_and_native_needs_no_runtime(monkeypatch,cls):
    import builtins
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND','native')
    monkeypatch.setenv('ECHOMIND_GENERAL_EXECUTOR','native')
    variable=f'ECHOMIND_{cls.agent_type.value.upper()}_EXECUTOR'
    original=builtins.__import__
    def unavailable(name,*args,**kwargs):
        if name.startswith(('agents.langchain_runtime','langchain.agents')):raise ImportError('offline missing runtime')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',unavailable)
    monkeypatch.setenv(variable,'native')
    assert cls(SDK(),'offline')._executor_name=='native'
    monkeypatch.setenv(variable,'langchain')
    with pytest.raises(RuntimeError,match='requirements-agent-runtime'):cls(SDK(),'offline')
    monkeypatch.setenv(variable,'invalid')
    with pytest.raises(ValueError,match=variable):cls(SDK(),'offline')


@pytest.fixture
def migrated_chat(monkeypatch,request):
    for role in ('GENERAL','BILLING','TECHNICAL'):
        monkeypatch.setenv(f'ECHOMIND_{role}_EXECUTOR','langchain')
    return request.getfixturevalue('chat_chain')


from test_billing_chat import chat_chain


def test_m01_real_chat_four_turns_uses_billing_framework(migrated_chat):
    send,memory,sdk,captured,roles=migrated_chat
    async def run():
        await send('我想申请退款，需要提供什么信息？')
        await send('订单号是 #EM4001。')
        third,response=await send('支付金额是 99 元，支付渠道是支付宝；请总结这笔订单退款还需要核验什么。')
        fourth,response4=await send('我前面提供了哪些信息，现在还缺什么？')
        for data,body in ((third,response),(fourth,response4)):
            assert data['missing_fields']==['date']
            assert data['billing_fields']['fields']['order_id']['values'][0]['value']=='EM4001'
            assert data['billing_fields']['fields']['amount']['values'][0]['value']=='99 CNY'
            assert data['billing_fields']['fields']['payment_channel']['values'][0]['value']=='支付宝'
            assert not data['business_verified'] and not data['can_confirm_refund']
            assert all(d['executor']=='langchain' and d['agent_type']=='billing' for d in body['generation_details'])
        assert len(sdk.messages.results)==4 and len(sdk.messages.packets)==4
    asyncio.run(run())


class MixedSDK:
    def __init__(self,intent):self.messages=self;self.intent=intent;self.calls=[]
    async def create(self,**kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not kwargs.get('tools'):
            if kwargs['messages'][0]['content'].startswith('你是客服 Response Composer'):
                return answer('技术与账单两个子问题的候选回复已合成。')
            return NS(content=[{'type':'text','text':json.dumps({'intent':self.intent,'confidence':.99,'reasoning':'offline fixture'})}])
        names={t['name'] for t in kwargs['tools']}
        role='technical' if 'lookup_error_code' in names else 'billing' if 'check_billing_fields' in names else 'general'
        if isinstance(kwargs['messages'][-1]['content'],list):return answer(role+'-handled')
        return role_tool(TechnicalAgent if role=='technical' else BillingAgent) if role!='general' else tool()


def install_sdk(api,sdk):
    api._orchestrator._intent_recognizer.client=sdk
    api._orchestrator._composer._client=sdk
    for agents in api._orchestrator._pool.values():
        for a in agents:a._client=sdk


def test_x01_real_chat_preserves_parallel_roles_and_trace_labels(migrated_chat):
    import api.main as api
    sdk=MixedSDK('technical_login');install_sdk(api,sdk)
    async def run():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as c:
            response=await c.post('/chat',json={'user_id':'offline','conv_id':'mixed','message':'请优先帮我排查登录 401，同时核实订单 #EM3001 为什么重复扣款。'})
            assert response.status_code==200,response.text
            body=response.json()
            assert body['primary_agent']=='technical' and body['supporting_agents']==['billing']
            details=[d for d in body['generation_details'] if d['stage']=='agent']
            assert {d['agent_type'] for d in details}=={'technical','billing'}
            assert all(d['executor']=='langchain' for d in details)
            assert {'lookup_error_code','check_billing_fields'} <= set(body['tools_used'])
            assert body['response_complete']
        await asyncio.sleep(0)
    asyncio.run(run())


@pytest.mark.parametrize('cls',ROLES)
def test_professional_failure_real_chat_falls_back_to_framework_general(migrated_chat,cls):
    import api.main as api
    sdk=MixedSDK('refund' if cls is BillingAgent else 'technical_login');install_sdk(api,sdk)
    failures=[]
    async def fail(**kwargs): failures.append(1);raise RuntimeError('offline professional failure')
    api._orchestrator._pool[cls.agent_type][0]._client=NS(messages=NS(create=fail))
    async def run():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as c:
            response=await c.post('/chat',json={'user_id':'offline','conv_id':'fallback','message':'我想申请退款' if cls is BillingAgent else '登录报401'})
            assert response.status_code==200,response.text
            body=response.json()
            assert body['agent_type']=='general' and body['response_complete']
            assert failures==[1]
            details=[d for d in body['generation_details'] if d['stage']=='agent']
            assert details and all(d['agent_type']=='general' and d['executor']=='langchain' for d in details)
        await asyncio.sleep(0)
    asyncio.run(run())

"""Real LangChain interfaces with fake SDK, no models or business storage."""
import asyncio
import copy
from types import SimpleNamespace as NS

import pytest
from anthropic.types import TextBlock, ToolUseBlock
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from core.agent_backend import agent_backend_name, make_agent_backend
from core.langchain_backend import EchoMindChatModel, LangChainAgentBackend, to_messages, to_provider
from agents.agent_orchestrator import BillingAgent, Request
from core.intent_recognizer import IntentCategory
from offline_protocol import protocol_text


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import httpx
    def blocked(*args, **kwargs):
        raise AssertionError('HTTP is forbidden in LangChain offline tests')
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', blocked)


class SDK:
    def __init__(self, *outcomes):
        self.messages = self
        self.outcomes = iter(outcomes)
        self.calls = []

    async def create(self, **request):
        self.calls.append(copy.deepcopy(request))
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def reply(text='答复', stop='end_turn', blocks=None):
    return NS(content=blocks if blocks is not None else [TextBlock(type='text', text=protocol_text(text))],
              stop_reason=stop, usage={'input_tokens': 13, 'output_tokens': 7})


def request():
    return dict(model='offline', max_tokens=99, temperature=0.1, system='角色与政策约束',
                messages=[{'role':'user','content':'问题'}])


def test_default_and_invalid_backend(monkeypatch):
    monkeypatch.delenv('ECHOMIND_AGENT_BACKEND', raising=False)
    assert agent_backend_name() == 'native'
    sdk = SDK()
    assert make_agent_backend(sdk, 'native') is sdk.messages
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND', 'misspelled')
    with pytest.raises(ValueError):
        BillingAgent(sdk, 'offline')


def test_native_does_not_import_langchain(monkeypatch):
    import builtins
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == 'core.langchain_backend' or name.startswith('langchain'):
            raise ImportError('intentionally unavailable')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert make_agent_backend(SDK(), 'native') is not None
    with pytest.raises(RuntimeError, match='requirements-langchain'):
        make_agent_backend(SDK(), 'langchain')


def test_mixed_tool_results_roundtrip_and_ids():
    messages = [
        {'role':'user','content':'输入'},
        {'role':'assistant','content':[{'type':'text','text':'查询'},
            {'type':'tool_use','id':'a','name':'one','input':{}},
            {'type':'tool_use','id':'b','name':'two','input':{'value':2}}]},
        {'role':'user','content':[
            {'type':'tool_result','tool_use_id':'a','content':'一'},
            {'type':'text','text':'[共享回答输入] 原始字段'},
            {'type':'tool_result','tool_use_id':'b','content':[{'type':'text','text':'二'}], 'is_error':True},
            {'type':'text','text':'附加依据'}]},
    ]
    converted = to_messages('系统约束', messages)
    assert [m.tool_call_id for m in converted if isinstance(m, ToolMessage)] == ['a','b']
    assert to_provider(converted) == {'system':'系统约束','messages':messages}


def test_standard_langchain_tool_call_message():
    result = to_provider([HumanMessage(content='问题'), AIMessage(content='',
        tool_calls=[{'name':'check','id':'c','args':{'x':1}}]),
        ToolMessage(content='结果',tool_call_id='c')])
    assert result['messages'][1]['content'] == [{'type':'tool_use','id':'c','name':'check','input':{'x':1}}]
    assert result['messages'][2]['content'][0]['tool_use_id'] == 'c'


def test_real_model_bind_tools_usage_and_stop():
    sdk = SDK(reply(stop='tool_use', blocks=[ToolUseBlock(type='tool_use',id='c',name='check',input={'x':1})]))
    model = EchoMindChatModel(sdk=sdk,model_name='offline')
    schema = {'name':'check','description':'说明','input_schema':{'type':'object'}}
    bound = model.bind_tools([schema])
    result = asyncio.run(bound.ainvoke([HumanMessage(content='输入')]))
    assert isinstance(result, AIMessage)
    assert result.tool_calls[0]['args'] == {'x':1}
    assert result.response_metadata['stop_reason'] == 'tool_use'
    assert result.response_metadata['provider_usage']['input_tokens'] == 13
    assert sdk.calls[0]['tools'] == [schema]
    assert len(sdk.calls) == 1
    with pytest.raises(ValueError):
        model.bind_tools([{'name':'missing-schema'}])


def test_injected_client_is_not_serialized():
    sdk = SDK()
    sdk.api_key = 'offline-credential-sentinel'
    model = EchoMindChatModel(sdk=sdk, model_name='offline')
    assert 'offline-credential-sentinel' not in model.model_dump_json()
    assert 'offline-credential-sentinel' not in repr(model)


@pytest.mark.parametrize('stop',['end_turn','max_tokens',None])
def test_bridge_preserves_payload_usage_stop_and_no_tracing(monkeypatch, stop):
    monkeypatch.setenv('LANGSMITH_TRACING','true')
    monkeypatch.setenv('LANGCHAIN_TRACING_V2','true')
    sdk = SDK(reply(stop=stop))
    options = request()
    options['extra_body'] = {'thinking':{'type':'disabled'}}
    result = asyncio.run(LangChainAgentBackend(sdk).create(**options))
    assert sdk.calls == [options]
    assert result.stop_reason == stop
    assert result.usage == {'input_tokens':13,'output_tokens':7}
    assert result.content[0]['text'] == protocol_text('答复')


def test_exception_has_one_attempt():
    sdk = SDK(RuntimeError('offline provider failure'))
    with pytest.raises(RuntimeError,match='offline provider failure'):
        asyncio.run(LangChainAgentBackend(sdk).create(**request()))
    assert len(sdk.calls) == 1


def test_attribute_based_blocks_remain_compatible():
    class LegacyToolBlock:
        type = 'tool_use'
        id = 'legacy'
        name = 'check'
        input = {'x': 1}
    sdk = SDK(reply(stop='tool_use', blocks=[LegacyToolBlock()]))
    result = asyncio.run(LangChainAgentBackend(sdk).create(**request()))
    assert result.content == [{'type':'tool_use','id':'legacy','name':'check','input':{'x':1}}]
    assert len(sdk.calls) == 1


def agent_req():
    return Request('订单号 #EM4001，支付99元，支付宝支付，退款还缺什么？', 'u', 'c',
                   intent=IntentCategory.REFUND, intent_group='billing')


def test_actual_agent_tool_loop_native_langchain_equivalence(monkeypatch):
    # This test compares MODEL backends inside the original loop. The separate
    # Billing executor switch is covered by test_role_runtime, not this unit.
    monkeypatch.setenv('ECHOMIND_BILLING_EXECUTOR', 'native')
    outcomes = [reply(stop='tool_use',blocks=[ToolUseBlock(type='tool_use',id='t1',
        name='check_billing_fields', input={})]), reply()]
    results, payloads = [], []
    for backend in ('native','langchain'):
        monkeypatch.setenv('ECHOMIND_AGENT_BACKEND',backend)
        sdk = SDK(*outcomes)
        result = asyncio.run(BillingAgent(sdk,'offline').handle(agent_req()))
        assert result.success, result.content
        assert result.tools_used == ['check_billing_fields']
        assert result.tool_traces[0]['success']
        assert all(d['backend'] == backend for d in result.generation_details)
        assert len(sdk.calls) == 2
        payloads.append(sdk.calls)
        results.append(result)
    # Normalize provider SDK objects only; all prompts, schemas, field packets,
    # tool ids/results, model parameters and protocol text must remain identical.
    from core.langchain_backend import _plain
    assert _plain(payloads[0]) == _plain(payloads[1])
    assert results[0].content == results[1].content


def test_truncated_tool_does_not_execute_or_retry(monkeypatch):
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND','langchain')
    sdk = SDK(reply(stop='max_tokens', blocks=[ToolUseBlock(type='tool_use',id='t1',
        name='check_billing_fields',input={})]))
    result = asyncio.run(BillingAgent(sdk,'offline').handle(agent_req()))
    assert result.truncated and not result.response_complete
    assert result.tools_used == result.tool_traces == []
    assert len(sdk.calls) == 1


@pytest.mark.parametrize('kind',['unauthorized','invalid_args'])
def test_tool_permission_and_validation_still_owned_by_agent(monkeypatch, kind):
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND','langchain')
    name = 'delete_business_database' if kind == 'unauthorized' else 'compare_amounts'
    sdk = SDK(reply(stop='tool_use', blocks=[ToolUseBlock(type='tool_use',id='bad',name=name,input={})]),reply())
    result = asyncio.run(BillingAgent(sdk,'offline').handle(agent_req()))
    assert not result.tool_traces[0]['success']
    assert len(sdk.calls) == 2
    assert '"success": false' in sdk.calls[1]['messages'][-1]['content'][0]['content']


def test_tool_loop_budget_unchanged(monkeypatch):
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND','langchain')
    tool = reply(stop='tool_use',blocks=[ToolUseBlock(type='tool_use',id='t',name='check_billing_fields',input={})])
    sdk = SDK(tool,tool,tool)
    result = asyncio.run(BillingAgent(sdk,'offline').handle(agent_req()))
    assert not result.success and len(sdk.calls) == 3
    assert result.tools_used == ['check_billing_fields'] * 3


@pytest.fixture
def langchain_chat_chain(monkeypatch, request):
    # Select through the production environment switch before constructing agents.
    monkeypatch.setenv('ECHOMIND_AGENT_BACKEND', 'langchain')
    return request.getfixturevalue('chat_chain')


def test_real_chat_shared_fields_via_langchain(langchain_chat_chain):
    from api import main as api
    for agents in api._orchestrator._pool.values():
        for agent in agents:
            assert agent._backend_name == 'langchain'
    send, memory, sdk, captured, roles = langchain_chat_chain
    async def scenario():
        await send('我想申请退款，需要提供什么信息？')
        await send('订单号是 #EM4001。')
        data, result = await send('支付金额是99元，支付渠道是支付宝；请总结还缺什么。')
        assert data['missing_fields'] == ['date']
        assert data['billing_fields']['fields']['order_id']['values'][0]['value'] == 'EM4001'
        assert captured[-1].entities['order_id'] == []
        assert result['response_complete']
    asyncio.run(scenario())


# This fixture uses fake Redis and provider SDK; no app lifespan/database runs.
from test_billing_chat import chat_chain

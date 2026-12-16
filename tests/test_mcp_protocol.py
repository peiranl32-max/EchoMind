"""Official SDK client/server over a real subprocess; all data is isolated/fake."""
import asyncio
import copy
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from echomind_tools.protocol import INPUT_SCHEMA, TOOL_NAME, MCPToolError
from echomind_tools.stdio_client import KnowledgeMCPClient, connect_stdio
from test_billing_chat import chat_chain


def parameters():
    from mcp import StdioServerParameters
    return StdioServerParameters(command=sys.executable,
        args=['-B','tests/mcp_fixture_server.py'], cwd=str(Path(__file__).resolve().parents[1]),
        env={'PYTHONPATH':os.pathsep.join(p for p in sys.path if p),'PYTHONDONTWRITEBYTECODE':'1'})


def test_real_sdk_initialize_discover_call_and_close(tmp_path):
    async def scenario():
        params=parameters();params.args.append(str(tmp_path/'server.pid'))
        async with connect_stdio(params) as client:
            assert client.protocol_version
            rows=await client.search_handler({'query':'退款','top_k':5})
            assert rows[0]['id']=='block-1' and rows[0]['metadata']=={'chunk_index':0}
            evidence={'protocol_version':client.protocol_version,'rows':rows,'transport':'stdio',
                      'initialize':True,'tools_list':True,'tools_call':True}
            (tmp_path/'mcp-wire-result.json').write_text(json.dumps(evidence,ensure_ascii=False),encoding='utf-8')
        assert not client.available
        pid=int((tmp_path/'server.pid').read_text(encoding='ascii'))
        if sys.platform == "win32":
            # os.kill(pid, 0) can terminate a live process on Windows. Only
            # query its state, including the case where the handle is gone.
            import pywintypes
            import win32api
            import win32con
            import win32event
            try:
                process = win32api.OpenProcess(win32con.SYNCHRONIZE, False, pid)
            except pywintypes.error as exc:
                assert exc.winerror == 87  # ERROR_INVALID_PARAMETER, no such PID
            else:
                try:
                    assert win32event.WaitForSingleObject(process, 0) == win32event.WAIT_OBJECT_0
                finally:
                    process.Close()
        else:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    asyncio.run(scenario())


@pytest.mark.parametrize('args',[{}, {'query':1}, {'query':'退款','top_k':0},
                              {'query':'退款','top_k':21}, {'query':'退款','unknown':True}])
def test_invalid_arguments_rejected_by_client_and_standard_server(args):
    async def scenario():
        async with connect_stdio(parameters()) as client:
            with pytest.raises(MCPToolError,match='mcp_invalid_arguments'):
                await client.search_handler(args)
            result=await client.session.call_tool(TOOL_NAME,arguments=args)
            assert result.isError
    asyncio.run(scenario())


def test_unknown_tool_and_remote_error_are_not_success():
    async def scenario():
        async with connect_stdio(parameters()) as client:
            result=await client.session.call_tool('refund_execute',arguments={})
            assert result.isError
            with pytest.raises(MCPToolError,match='^mcp_tool_error$'):
                await client.search_handler({'query':'offline-error'})
            assert (await client.search_handler({'query':'退款'}))[0]['content']
    asyncio.run(scenario())


@pytest.mark.parametrize('query,error',[('offline-slow','mcp_timeout'),('offline-crash','mcp_transport_error')])
def test_real_timeout_disconnect_no_automatic_replay(query,error):
    async def scenario():
        async with connect_stdio(parameters()) as client:
            client.timeout_s=.1 if query=='offline-slow' else 5
            with pytest.raises(MCPToolError,match=error):
                await client.search_handler({'query':query})
            assert not client.available
            with pytest.raises(MCPToolError,match='mcp_connection_unavailable'):
                await client.search_handler({'query':'退款'})
    asyncio.run(scenario())


@pytest.mark.parametrize('value',[{}, {'results':None}, {'results':[1]},
                                  {'results':[{'content':42}]}, {'results':[],'extra':1}])
def test_malformed_success_result_is_rejected(value):
    async def call_tool(*a,**kw):return NS(isError=False,structuredContent=value,content=[])
    client=KnowledgeMCPClient(NS(call_tool=call_tool))
    with pytest.raises(MCPToolError,match='mcp_invalid_result'):
        asyncio.run(client.search_handler({'query':'退款'}))


def test_text_result_compatibility():
    async def call_tool(*a,**kw):
        return NS(isError=False,structuredContent=None,
                  content=[NS(type='text',text=json.dumps({'results':[{'content':'原始正文'}]}))])
    assert asyncio.run(KnowledgeMCPClient(NS(call_tool=call_tool)).search_handler({'query':'退款'}))==[{'content':'原始正文'}]


@pytest.mark.parametrize('content',[[],[NS(type='text',text='not json')],[NS(type='image')]])
def test_invalid_unstructured_result(content):
    async def call_tool(*a,**kw):return NS(isError=False,structuredContent=None,content=content)
    with pytest.raises(MCPToolError,match='mcp_invalid_result'):
        asyncio.run(KnowledgeMCPClient(NS(call_tool=call_tool)).search_handler({'query':'退款'}))


@pytest.mark.parametrize('case',['missing','duplicate','schema','pagination'])
def test_discovery_contract_rejects_incompatible_servers(case):
    tool=NS(name=TOOL_NAME,inputSchema=copy.deepcopy(INPUT_SCHEMA))
    async def initialize():return NS(capabilities=NS(tools=NS()),protocolVersion='fixture')
    async def list_tools(cursor=None):
        tools=[] if case=='missing' else [tool,tool] if case=='duplicate' else [tool]
        return NS(tools=tools,nextCursor='repeated' if case=='pagination' else None)
    if case=='schema':tool.inputSchema={'type':'object'}
    client=KnowledgeMCPClient(NS(initialize=initialize,list_tools=list_tools))
    with pytest.raises(MCPToolError):asyncio.run(client.initialize())


def test_cancellation_is_not_retried_or_marked_success():
    calls=[]
    async def call_tool(*a,**kw):
        calls.append(1)
        raise asyncio.CancelledError
    client=KnowledgeMCPClient(NS(call_tool=call_tool))
    with pytest.raises(asyncio.CancelledError):asyncio.run(client.search_handler({'query':'退款'}))
    assert calls==[1] and not client.available


def manager(client):
    from echomind_tools.tool_manager import MCPToolManager, Tool
    m=MCPToolManager('offline-placeholder')
    m.register(Tool(TOOL_NAME,'offline',client.search_handler,INPUT_SCHEMA,cache_ttl=300,supports_rerank=True))
    return m


def test_actual_mcp_manager_rewrite_merge_rerank_and_agent_tool_adapter():
    from agents.tools import build_shared_rag_tools
    from agents.agent_orchestrator import Request
    async def scenario():
        async with connect_stdio(parameters()) as client:
            m=manager(client);calls=[]
            async def rewrite(q,n):return ['退款','审核']
            async def rerank(q,rows,k):
                calls.append(copy.deepcopy(rows))
                assert len(rows)==1 and rows[0]['score']==.9
                assert '冻结测试资料' in m._rerank_candidate_text(0,rows[0])
                return rows[:k]
            m.rewrite_query=rewrite;m._rerank=rerank
            tool=build_shared_rag_tools(m)['search_knowledge_base']
            result=await tool.handler(Request('退款','u','c'),{'query':'退款','top_k':5})
            assert result['success'] and result['reranked'] and len(result['results'])==1
            assert len(calls)==1
            cached=await m.call(TOOL_NAME,{'query':'退款','top_k':5})
            assert cached.cached and cached.data[0]['id']=='block-1'
    asyncio.run(scenario())


def test_remote_tool_error_reaches_existing_manager_failure_path():
    async def scenario():
        async with connect_stdio(parameters()) as client:
            m=manager(client)
            result=await m.call(TOOL_NAME,{'query':'offline-error'})
            assert not result.success and 'mcp_tool_error' in result.error
            assert m._tools[TOOL_NAME].stats.failed==1
            assert not result.cached
    asyncio.run(scenario())


def test_readonly_connector_never_creates_seeds_or_falls_back(monkeypatch):
    import echomind_tools.knowledge_base as kb
    calls=[]
    class Client:
        def heartbeat(self):calls.append('heartbeat')
        def get_collection(self,**kw):calls.append(kw);return NS()
        def get_or_create_collection(self,**kw):raise AssertionError('must not create')
    monkeypatch.setattr(kb.chromadb,'HttpClient',lambda **kw:Client())
    monkeypatch.setattr(kb.chromadb,'PersistentClient',lambda **kw:pytest.fail('must not fall back'))
    monkeypatch.setattr(kb.KnowledgeBase,'_load_default_docs',lambda *a:pytest.fail('must not seed'))
    result=kb.KnowledgeBase.connect_readonly('isolated-host',8000)
    assert result._use_server and calls==['heartbeat',{'name':'knowledge_base'}]


def test_child_environment_and_fixed_command(monkeypatch):
    from echomind_tools.connection import server_parameters
    monkeypatch.setenv('ANTHROPIC_API_KEY','synthetic-not-a-real-key')
    monkeypatch.setenv('CHROMA_HOST','isolated-host')
    params=server_parameters()
    assert params.command==sys.executable
    assert params.args==['-B','-m','echomind_tools.stdio_server']
    assert 'ANTHROPIC_API_KEY' not in params.env
    assert set(params.env)<= {'CHROMA_HOST','CHROMA_PORT','PYTHONDONTWRITEBYTECODE','PYTHONPATH'}


@pytest.mark.parametrize('timeout',[0,-1,float('nan'),float('inf')])
def test_invalid_timeout_fails_immediately(timeout):
    with pytest.raises(ValueError):KnowledgeMCPClient(NS(),timeout)


def test_mcp_backend_requires_explicit_knowledge_host(monkeypatch):
    from echomind_tools.connection import server_parameters
    monkeypatch.delenv('CHROMA_HOST',raising=False)
    with pytest.raises(ValueError,match='CHROMA_HOST'):server_parameters()


@pytest.mark.parametrize('backend',['local','mcp-stdio'])
def test_lifespan_backend_selection_and_shutdown(monkeypatch,backend):
    import echomind_tools.connection as connection
    from echomind_tools import stdio_client
    from echomind_tools.knowledge_base import KnowledgeBase
    monkeypatch.setenv('ECHOMIND_KNOWLEDGE_BACKEND',backend)
    events=[]
    async def handler(params,context):return []
    if backend=='local':
        async def count():return 1
        monkeypatch.setattr(connection,'server_parameters',lambda:pytest.fail('local must not spawn'))
        monkeypatch.setattr(KnowledgeBase,'__new__',staticmethod(lambda cls,**kw:NS(search_handler=handler,doc_count_async=count)))
    else:
        monkeypatch.setattr(connection,'server_parameters',lambda:NS())
        @asynccontextmanager
        async def connect(*a):
            events.append('open')
            try:yield NS(search_handler=handler)
            finally:events.append('close')
        monkeypatch.setattr(stdio_client,'connect_stdio',connect)
    async def scenario():
        async with connection.knowledge_backend() as call:
            assert await call({'query':'退款'},None)==[]
    asyncio.run(scenario())
    assert events==(['open','close'] if backend=='mcp-stdio' else [])


def test_actual_chat_fake_model_calls_real_mcp_server(chat_chain,monkeypatch):
    from offline_protocol import protocol_text
    from agents.tools import build_shared_rag_tools
    import api.main as api
    class SDK:
        def __init__(self):self.messages=self;self.calls=[]
        async def create(self,**kw):
            self.calls.append(kw)
            if not kw.get('tools'):
                return NS(content=[{'type':'text','text':json.dumps({'intent':'refund','confidence':.99})}])
            content=kw['messages'][-1]['content']
            if isinstance(content,list):
                result=json.loads(next(x['content'] for x in content if x['type']=='tool_result'))
                return NS(content=[{'type':'text','text':protocol_text(json.dumps(result,ensure_ascii=False))}],stop_reason='end_turn')
            return NS(content=[{'type':'tool_use','id':'mcp-offline-call','name':'search_knowledge_base',
                               'input':{'query':'退款','top_k':5}}],stop_reason='tool_use')
    sdk=SDK()
    api._orchestrator._intent_recognizer.client=sdk
    for group in api._orchestrator._pool.values():
        for agent in group:agent._client=sdk
    async def scenario():
        import httpx
        async with connect_stdio(parameters()) as client:
            m=manager(client)
            async def rewrite(q,n):return [q]
            async def rerank(q,rows,k):return rows[:k]
            m.rewrite_query=rewrite;m._rerank=rerank
            api._orchestrator.set_shared_tools(build_shared_rag_tools(m))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as c:
                response=await c.post('/chat',json={'message':'退款政策是什么','user_id':'mcp-offline','conv_id':'mcp-new'})
                assert response.status_code==200,response.text
                body=response.json()
                assert 'search_knowledge_base' in body['tools_used']
                result=json.loads(body['response'])
                assert result['success'] and result['results'][0]['id']=='block-1'
                assert body['response_complete']
            await asyncio.sleep(0)
    asyncio.run(scenario())

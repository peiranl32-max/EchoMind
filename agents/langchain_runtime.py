"""Role execution through actual LangChain create_agent/ToolNode.

Middleware preserves EchoMind's bounded calls, protocol, provenance and tool
permissions. Each invocation owns its graph, tool lock, facts and traces. No
memory store, checkpointer, retries, automatic repair or extra models are added.
"""
import asyncio
import inspect
import json
import time
from copy import deepcopy

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langsmith import tracing_context

from agents.assessment_basis import BusinessObservation
from agents.reply_sections import render_reply
from agents.request_messages import initial_messages
from agents.response_inputs import response_inputs
from core.langchain_backend import EchoMindChatModel, to_messages
from core.llm_utils import extract_text_content


class EchoMindAgentMiddleware(AgentMiddleware):
    def __init__(self, agent, req, tools):
        self.agent, self.req, self.registry = agent, req, tools
        self.role = agent.agent_type.value
        self.calls = 0
        self.enriched = 0
        self.waiting_tools = False
        self.group = None
        self.groups = {}
        self.raw_calls = {}
        self.used, self.traces, self.details = [], [], []
        self.documents, self.observations = [], []
        self.result = None
        self.tool_lock = asyncio.Lock()

    def error(self, message):
        from agents.agent_orchestrator import AgentCallError
        return AgentCallError(message, self.used, self.traces)

    async def abefore_model(self, state, runtime):
        if self.calls >= 3:
            raise self.error(f'{self.role} 工具调用超过最大轮数')
        if self.waiting_tools and self.enriched < self.calls:
            self.enriched = self.calls
            packet = response_inputs(self.req, self.registry, self.documents, self.observations)
            return {'messages': [HumanMessage(content=[{'type':'text', 'text': '[共享回答输入]\n' + json.dumps(packet, ensure_ascii=False)}],
                additional_kwargs={'native_group': self.group})]}
        return None

    async def awrap_model_call(self, request, handler):
        # No retry: the framework handler is awaited exactly once per model turn.
        self.calls += 1
        response = await handler(request)
        message = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
        if message is None:
            raise self.error('LangChain 未返回 AIMessage')
        stop = message.response_metadata.get('stop_reason')
        inputs = response_inputs(self.req, self.registry, self.documents, self.observations)
        raw = extract_text_content(message.content)
        blocks = [b for b in message.content if isinstance(b, dict) and b.get('type') == 'tool_use'] if isinstance(message.content, list) else []
        rendered, validation = render_reply(raw, inputs['reply_materials'],
            truncated=stop == 'max_tokens', protocol_required=not blocks)
        if blocks and stop != 'max_tokens':
            validation.update(protocol_status='tool_pending', protocol_valid=True)
        self.details.append({'stage':'agent','agent_type':self.role,'backend':'langchain',
            'executor':'langchain','stop_reason':stop,'max_tokens':self.agent.profile.max_tokens,
            'raw_response_text':raw,'output_validation':validation})
        if stop == 'max_tokens' or not blocks:
            from agents.agent_orchestrator import AgentCallResult
            self.result = AgentCallResult(content=rendered, tools_used=list(self.used),
                tool_traces=list(self.traces), response_complete=stop != 'max_tokens' and validation['protocol_valid'],
                truncated=stop == 'max_tokens', stop_reason=stop, generation_details=self.details,
                assessment_basis=inputs['assessment_basis'], reply_materials=inputs['reply_materials'])
            self.waiting_tools = False
        else:
            # Invalid tool envelopes are never normalized into executable calls.
            ids = [b.get('id') for b in blocks]
            if (len(message.tool_calls) != len(blocks) or any(not isinstance(i,str) or not i for i in ids)
                    or len(set(ids)) != len(ids)):
                raise self.error('模型工具调用格式无效或调用ID重复，未执行工具')
            self.waiting_tools = True
            self.group = f'{self.role}-tool-round-{self.calls}'
            for block in blocks:
                self.groups[block['id']] = self.group
                self.raw_calls[block['id']] = block
        return response

    @hook_config(can_jump_to=['end'])
    async def aafter_model(self, state, runtime):
        # Explicit END stops the framework ToolNode even when a truncated message
        # still contains tool_calls. Invalid final JSON is terminal, not repaired.
        return {'jump_to':'end'} if self.result is not None else None

    async def awrap_tool_call(self, request, handler):
        # ToolNode owns dispatch and execution. Serialize declaration-order calls
        # to preserve the native tool/result order and evidence update semantics.
        async with self.tool_lock:
            call = request.tool_call
            name, call_id = call['name'], call['id']
            args = self.raw_calls[call_id]['input']
            spec = self.registry.get(name)
            started = time.monotonic()
            success, result_success, error = True, None, ''
            try:
                if spec is None:
                    raise ValueError(f'工具不在 {self.role} Agent 白名单中')
                self.agent._validate_tool_input(spec, args)
                # This is the actual LangChain ToolNode -> StructuredTool call,
                # not a manual invocation of the original native loop.
                outcome = await handler(request)
                if not isinstance(outcome, ToolMessage) or outcome.status == 'error':
                    raise ValueError(str(getattr(outcome, 'content', '工具返回格式错误')))
                original = outcome.artifact
                if isinstance(original, BusinessObservation):
                    if original.tool_name == name:
                        self.observations.append(original)
                    result = original.tool_result()
                else:
                    result = original
                self.used.append(name)
                if isinstance(result, dict) and 'success' in result:
                    result_success = bool(result['success'])
            except Exception as exc:
                success = False
                error = str(exc)
                result = {'success':False, 'error':error}
            if not error and isinstance(result, dict):
                error = str(result.get('error', '') or '')
            self.traces.append({'agent_type':self.role,'tool_name':name,'tool_use_id':call_id,
                'input':dict(args),'success':success,'result_success':result_success,
                'latency_ms':round((time.monotonic()-started)*1000,1),
                'cached':bool(result.get('cached')) if isinstance(result,dict) else False,
                'reranked':bool(result.get('reranked')) if isinstance(result,dict) else False,'error':error})
            if (name == 'search_knowledge_base' and success and isinstance(result, dict)
                    and result.get('success') and isinstance(result.get('results'), list)):
                self.documents.extend(result['results'])
            return ToolMessage(content=json.dumps(result,ensure_ascii=False), tool_call_id=call_id,
                additional_kwargs={'native_group':self.groups[call_id]})


def _structured_tool(spec, req):
    async def execute(**args):
        result = spec.handler(req, args)
        if inspect.isawaitable(result):
            result = await result
        display = result.tool_result() if isinstance(result, BusinessObservation) else result
        return json.dumps(display, ensure_ascii=False), result
    return StructuredTool.from_function(coroutine=execute, name=spec.name,
        description=spec.description, args_schema=deepcopy(spec.input_schema), infer_schema=False,
        response_format='content_and_artifact', metadata={'echomind_input_schema':deepcopy(spec.input_schema)})


async def run_agent(agent, req, *, factory=None):
    tools = agent.get_tools()
    middleware = EchoMindAgentMiddleware(agent, req, tools)
    model = EchoMindChatModel(sdk=agent._client, model_name=agent._model,
        max_tokens=agent.profile.max_tokens, temperature=agent.profile.temperature)
    runtime = (factory or create_agent)(model=model, tools=[_structured_tool(s,req) for s in tools.values()],
        system_prompt=agent._build_system_prompt(req), middleware=[middleware])
    try:
        with tracing_context(enabled=False):
            await runtime.ainvoke({'messages':to_messages(None,initial_messages(agent,req))},
                                  config={'callbacks':[], 'recursion_limit':40})
        if middleware.result is None:
            raise middleware.error('LangChain Agent 未返回最终结果')
        return middleware.result
    except Exception as exc:
        from agents.agent_orchestrator import AgentCallError
        if isinstance(exc, AgentCallError):
            raise
        raise middleware.error(str(exc)) from exc

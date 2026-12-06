"""LangChain chat-model integration over the project's existing async SDK.

Only the model/message boundary changes. Tool execution, permissions, retries,
completion checks and rendering remain owned by EchoMind. No client/key is
constructed here, and automatic LangSmith tracing is disabled for this path.
"""
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langsmith import tracing_context
from pydantic import PrivateAttr


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    # Preserve the original SDK boundary's attribute-based block protocol too.
    # Real SDK models use model_dump above; older adapters may use plain objects.
    if hasattr(value, '__dict__'):
        fields = {k: v for k, v in vars(value).items() if not k.startswith('_')}
        for key in ('type', 'text', 'id', 'name', 'input'):
            if hasattr(value, key):
                fields[key] = getattr(value, key)
        return {k: _plain(v) for k, v in fields.items()}
    return deepcopy(value)


def to_messages(system: Optional[str], messages: List[dict]) -> List[BaseMessage]:
    """Preserve native block order/grouping, including mixed tool results/text."""
    result: List[BaseMessage] = []
    if system:
        result.append(SystemMessage(content=system))
    for group, message in enumerate(messages):
        content = _plain(message['content'])
        role = message['role']
        if role not in ('user', 'assistant'):
            raise ValueError(f'Unsupported provider message role: {role}')
        if role == 'user' and isinstance(content, list):
            pending = []
            for block in content:
                if isinstance(block, dict) and block.get('type') == 'tool_result':
                    if pending:
                        result.append(HumanMessage(content=pending,
                            additional_kwargs={'native_group': group}))
                        pending = []
                    extra = {k: v for k, v in block.items()
                             if k not in ('content', 'tool_use_id', 'type')}
                    result.append(ToolMessage(content=block['content'],
                        tool_call_id=block['tool_use_id'],
                        additional_kwargs={'native_group': group, 'native_extra': extra}))
                else:
                    pending.append(block)
            if pending or not content:
                result.append(HumanMessage(content=pending,
                    additional_kwargs={'native_group': group}))
        else:
            cls = AIMessage if role == 'assistant' else HumanMessage
            result.append(cls(content=content, additional_kwargs={'native_group': group}))
    return result


def to_provider(messages: List[BaseMessage]) -> dict:
    result, system = [], []
    previous_group = object()
    for message in messages:
        if isinstance(message, SystemMessage):
            system.append(message.content)
            continue
        group = message.additional_kwargs.get('native_group', object())
        if isinstance(message, ToolMessage):
            role = 'user'
            content = [{'type': 'tool_result', 'tool_use_id': message.tool_call_id,
                        'content': _plain(message.content),
                        **message.additional_kwargs.get('native_extra', {})}]
        elif isinstance(message, (AIMessage, HumanMessage)):
            role = 'assistant' if isinstance(message, AIMessage) else 'user'
            content = _plain(message.content)
            # Standard LangChain tool calls are supported as well as native blocks.
            if isinstance(message, AIMessage) and message.tool_calls:
                blocks = content if isinstance(content, list) else (
                    [{'type': 'text', 'text': content}] if content else [])
                if not any(isinstance(b, dict) and b.get('type') == 'tool_use' for b in blocks):
                    content = blocks + [{'type': 'tool_use', 'id': t['id'],
                        'name': t['name'], 'input': t['args']} for t in message.tool_calls]
        else:
            raise ValueError(f'Unsupported LangChain message: {type(message).__name__}')
        if result and group == previous_group and role == result[-1]['role']:
            result[-1]['content'].extend(content)
        else:
            result.append({'role': role, 'content': content})
        previous_group = group
    request = {'messages': result}
    if system:
        if not all(isinstance(s, str) for s in system):
            raise ValueError('Only text system messages are supported')
        request['system'] = '\n\n'.join(system)
    return request


class EchoMindChatModel(BaseChatModel):
    """Async-only LangChain model using an injected Anthropic-compatible client.

    bind_tools accepts native {name, description, input_schema} definitions
    and LangChain BaseTool instances. It exposes schemas, never invokes handlers.
    """
    model_name: str
    max_tokens: int = 1024
    temperature: float = 0.2
    _sdk: Any = PrivateAttr()

    def __init__(self, *, sdk: Any, **kwargs: Any):
        super().__init__(cache=False, **kwargs)
        self._sdk = sdk

    @property
    def _llm_type(self) -> str:
        return 'echomind-anthropic-compatible'

    @property
    def _identifying_params(self) -> dict:
        return {'model_name': self.model_name}

    def bind_tools(self, tools, **kwargs):
        from langchain_core.tools import BaseTool
        schemas = []
        for tool in tools:
            if isinstance(tool, BaseTool):
                original = (tool.metadata or {}).get('echomind_input_schema')
                schema = original if original is not None else (tool.args_schema if isinstance(tool.args_schema, dict) else tool.get_input_schema().model_json_schema())
                tool = {'name':tool.name, 'description':tool.description, 'input_schema':schema}
            if not isinstance(tool, dict) or not {'name', 'input_schema'} <= tool.keys():
                raise ValueError('Expected a native EchoMind tool schema')
            schemas.append(deepcopy(tool))
        return self.bind(tools=schemas, **{k:v for k,v in kwargs.items() if v is not None})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError('EchoMindChatModel is async-only; use ainvoke()')

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        request = to_provider(messages)
        request.update(model=self.model_name, max_tokens=self.max_tokens,
                       temperature=self.temperature)
        if stop is not None:
            request['stop_sequences'] = stop
        request.update(kwargs)
        # Exactly one SDK attempt here; SDK retry policy remains unchanged.
        response = await self._sdk.messages.create(**request)
        content = _plain(response.content or [])
        calls = []
        for block in content:
            if (isinstance(block, dict) and block.get('type') == 'tool_use'
                    and isinstance(block.get('input'), dict)
                    and isinstance(block.get('name'), str)
                    and isinstance(block.get('id'), str)):
                calls.append({'name': block['name'], 'args': block['input'],
                              'id': block['id'], 'type': 'tool_call'})
        metadata = {'stop_reason': getattr(response, 'stop_reason', None),
                    'provider_usage': _plain(getattr(response, 'usage', None))}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content=content, tool_calls=calls, response_metadata=metadata))])


class LangChainAgentBackend:
    """Bridge existing Agent requests through real LangChain ainvoke/bind_tools."""
    def __init__(self, sdk: Any):
        self._sdk = sdk

    async def create(self, **request):
        options = dict(request)
        messages = to_messages(options.pop('system', None), options.pop('messages'))
        model = EchoMindChatModel(sdk=self._sdk, model_name=options.pop('model'),
            max_tokens=options.pop('max_tokens'), temperature=options.pop('temperature', 0.2))
        tools = options.pop('tools', None)
        bound = model.bind_tools(tools) if tools else model
        # No tracing upload, fallback or with_retry is added by this integration.
        with tracing_context(enabled=False):
            answer = await bound.ainvoke(messages, config={'callbacks': []}, **options)
        return SimpleNamespace(content=answer.content,
            stop_reason=answer.response_metadata.get('stop_reason'),
            usage=answer.response_metadata.get('provider_usage'))

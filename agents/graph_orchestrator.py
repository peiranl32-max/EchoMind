"""Request-local orchestration graph. No persistence, retries, or extra models."""
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langsmith import tracing_context

from agents.agent_orchestrator import AgentType, AgentResponse, OrchestratorResult


def merge_outcomes(left, right):
    # Branch completion order must never change primary/supporting order.
    if left.keys() & right.keys():
        raise RuntimeError('Duplicate orchestration branch result')
    return {**left, **right}


class State(TypedDict, total=False):
    req: Any
    decision: Any
    t0: float
    forced: bool
    outcomes: Annotated[dict, merge_outcomes]
    result: Any


class Actor(TypedDict, total=False):
    req: Any
    planned: Any
    slot: int
    agent: Any
    response: Any
    error: Any
    needs_fallback: bool
    outcomes: dict


class ActorOutput(TypedDict):
    outcomes: dict


def actor_graph(orch):
    def select(s):
        try:
            agent = orch._best_agent(s['planned'])
            if agent is None:
                agent = orch._best_agent(AgentType.GENERAL)
            return {'agent': agent}
        except Exception as exc:
            return {'error': exc}

    async def invoke(s):
        if s.get('error') is not None:
            return {}
        if s['agent'] is None:
            return {'response': AgentResponse(AgentType.GENERAL, '服务暂时不可用，请稍后重试。',
                                              False, response_complete=False)}
        try:
            r = await s['agent'].handle(s['req'])
            eligible = (not r.success and not r.truncated
                and not any(d.get('output_validation', {}).get('protocol_valid') is False
                            for d in r.generation_details)
                and s['planned'] not in (AgentType.GENERAL, AgentType.ESCALATION))
            return {'response': r, 'needs_fallback': eligible}
        except Exception as exc:
            return {'error': exc}

    def after_invoke(s):
        if s.get('error') is not None or s['agent'] is None:
            return 'finish'
        return 'fallback' if s.get('needs_fallback') else 'finish'

    async def fallback(s):
        try:
            agent = orch._best_agent(AgentType.GENERAL)
            if agent is None:
                return {}
            return {'response': await agent.handle(s['req'])}
        except Exception as exc:
            return {'error': exc}

    def finish(s):
        return {'outcomes': {s['slot']: s.get('error') or s['response']}}

    g = StateGraph(Actor, output_schema=ActorOutput)
    for name, node in [('select', select), ('invoke', invoke), ('fallback', fallback),
                       ('finish', finish)]:
        g.add_node(name, node)
    g.add_edge(START, 'select'); g.add_edge('select', 'invoke')
    g.add_conditional_edges('invoke', after_invoke,
                           {x: x for x in ('fallback', 'finish')})
    g.add_edge('fallback', 'finish')
    g.add_edge('finish', END)
    return g.compile()


def build_graph(orch):
    async def recognize(s):
        req = s['req']
        if req.intent is None:
            intent = await orch._intent_recognizer.recognize(req.message, history=req.history)
            req.intent, req.intent_group = intent.intent, intent.intent_group
            req.urgency, req.intent_confidence = intent.urgency, intent.confidence
        return {'req': req}

    def clarify(s):
        req = s['req']
        from evaluation.routing_policy.journal import observe_clarification
        observe_clarification(orch, req)
        return {'result': OrchestratorResult(
            request_id=req.request_id,
            response='我还不能确定您要处理的是哪类问题。请补充一下是订单物流、退款账单、账户资料，还是技术故障？',
            agent_type=AgentType.GENERAL, intent=req.intent, escalated=False,
            latency_ms=(time.monotonic()-s['t0'])*1000,
            agent_types=[AgentType.GENERAL], primary_agent=AgentType.GENERAL,
            routing_reason='低置信度 OTHER 意图，先澄清用户需求',
            routing_confidence=req.intent_confidence)}

    def route(s):
        decision = s.get('decision') if s['forced'] else orch._route_decision(s['req'])
        from evaluation.routing_policy.journal import observe_selection
        observe_selection(orch, s['req'], decision, caller_provided=s['forced'])
        # Preserve legacy parallel latency: starts after intent recognition/routing.
        return {'decision': decision, 't0': time.monotonic() if decision.multi_agent else s['t0']}

    def dispatch(s):
        prepare = getattr(orch, '_prepare_branch', None)
        req = s['req']
        return [Send('actor', {'req': prepare(req, kind) if prepare else req, 'planned': kind, 'slot': i})
                for i, kind in enumerate(s['decision'].agent_types)]

    async def assemble(s):
        responses = [s['outcomes'][i] for i in range(len(s['decision'].agent_types))]
        if s['forced'] or s['decision'].multi_agent:
            result = await orch._parallel_result(s['req'], s['decision'], responses, s['t0'])
        else:
            if isinstance(responses[0], Exception):
                raise responses[0]
            result = orch._single_result(s['req'], s['decision'], responses[0], s['t0'])
        # Shared assemblers apply final boundary and record once.
        return {'result': result}

    def record_clarification(s):
        orch._record_tool_trace(s['result'])
        return {}

    g = StateGraph(State)
    g.add_node('recognize', recognize); g.add_node('clarify', clarify)
    g.add_node('route', route); g.add_node('actor', actor_graph(orch))
    g.add_node('assemble', assemble); g.add_node('record_clarification', record_clarification)
    g.add_conditional_edges(START, lambda s: 'route' if s['forced'] else 'recognize')
    g.add_conditional_edges('recognize', lambda s: 'clarify' if orch._needs_clarification(s['req']) else 'route')
    g.add_edge('clarify', 'record_clarification'); g.add_edge('record_clarification', END)
    g.add_conditional_edges('route', dispatch, ['actor'])
    g.add_edge('actor', 'assemble'); g.add_edge('assemble', END)
    return g.compile()


async def run_graph(orch, req, decision=None):
    # Compile per invocation: no mutable request state shared across users/threads.
    with tracing_context(enabled=False):
        state = await build_graph(orch).ainvoke(
            {'req': req, 'decision': decision, 'forced': decision is not None,
             't0': time.monotonic(), 'outcomes': {}},
            config={'callbacks': [], 'recursion_limit': 30})
    return state['result']

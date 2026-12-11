"""Hospital roles on EchoMind's existing orchestrator and bounded tool loop."""

import asyncio
import inspect
import json
from collections import deque
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from anthropic import APIError

from agents.agent_orchestrator import (
    AgentOrchestrator, AgentProfile, AgentType, BaseAgent, ComposedText, Request, RoutingDecision,
)
from agents.reply_sections import PROTOCOL, materials, render_reply
from agents.tools import make_tool
from core.intent_recognizer import IntentCategory, UrgencyLevel
from core.llm_utils import extract_text_content
from workflows.hospital_booking import CAMPUSES, DEPARTMENTS
from workflows.hospital_language import interpret_hospital_chat, outside_hospital_scope, public_intent_terms
from workflows.hospital_navigation import get_guide, retrieve_guidance


_ROLES = {
    "navigation": (AgentType.GENERAL, "navigation", "门诊导航", "说明模拟院区与预约指南"),
    "availability": (AgentType.TECHNICAL, "availability", "号源查询", "解释模拟号源查询规则"),
    "booking": (AgentType.BILLING, "booking", "预约办理", "解释模拟确认预约规则"),
    "cancel": (AgentType.BILLING, "booking", "预约办理", "解释模拟取消预约规则"),
    "reschedule": (AgentType.BILLING, "booking", "预约办理", "解释模拟改期规则"),
    "visit": (AgentType.GENERAL, "navigation", "门诊导航", "说明模拟初诊和报到须知"),
}
_ROLE_NAMES = {role: name for role, name, _, _ in _ROLES.values()}
_GUIDANCE_LEADS = {
    "navigation": "可以先看院区、科室和预约规则。",
    "availability": "查号时，先核对院区、科室和就诊日期。",
    "booking": "确定时段后，请在预约页核对条件。",
    "cancel": "如果要退号，请先打开已确认的预约单。",
    "reschedule": "如果要改期，请先打开原预约确认单。",
    "visit": "可以先查看初诊和报到须知。",
}
_TOOL = "search_knowledge_base"
_NO_GUIDES = "暂时没有可核对的模拟预约指南。"
_GUIDANCE_PROMPT = (
    "你是模拟医院的预约指南助手。结合任务、已选条件、近期行政话题和匹配词，从 source_references 中选出"
    "直接回答问题的编号。每项不同的任务都要覆盖，保留规则条件和步骤顺序。只输出一个 JSON 对象，"
    f'格式为 {{"format":"{PROTOCOL}","summary":"","policy_refs":["原文编号"]}}。'
    "可从 allowed_openings 选择一句适用的开头作为 summary，也可留空。只能引用已给出的编号。"
)
_INTENT_PROMPT = (
    '你是模拟预约意图仲裁器。依据候选任务、公开触发词和本地分数选一个最可能的任务，只输出 '
    '{"intent":"候选任务"}。这里不修改查询条件、预约状态，也不做分诊。'
)


@dataclass
class _HospitalRequest(Request):
    hospital_intent: str = "navigation"
    question: str = ""
    trusted_message: str | None = None
    citations: list[dict] = field(default_factory=list)
    retrieval_status: str = "not_run"
    supporting_intents: tuple[str, ...] = ()
    branches: dict = field(default_factory=dict)


class _HospitalAgent(BaseAgent):
    system_prompt = "只处理模拟医院的行政预约指南。号源和预约状态以预约服务为准。"

    def _build_system_prompt(self, req):
        return self.system_prompt

    def _build_role_packet(self, req):
        return json.dumps({
            "role": self.profile.role,
            "intent": req.hospital_intent,
            "working_memory": req.history or [],
        }, ensure_ascii=False)


class _HospitalOrchestrator(AgentOrchestrator):
    def __init__(self, agents):
        # The shared run/dispatch path uses the domain pool without constructing the retail SDK or routing journal.
        self._routing_journal = self._graph_runner = None
        self._recent_tool_traces = deque(maxlen=200)
        self._pool = {agent.agent_type: [agent] for agent in agents}
        self._composer = _GuideComposer()

    def _route_decision(self, req):
        role = _ROLES[req.hospital_intent][0]
        supporting = list(dict.fromkeys(
            _ROLES[intent][0] for intent in req.supporting_intents if _ROLES[intent][0] != role
        ))
        return RoutingDecision(primary_agent=role, supporting_agents=supporting, reason="门诊预约场景路由", confidence=1.0)

    async def _execute(self, req, agent_type):
        if not req.supporting_intents:
            return await super()._execute(req, agent_type)
        primary = _ROLES[req.hospital_intent][0]
        intent = req.hospital_intent if agent_type == primary else next(
            intent for intent in req.supporting_intents if _ROLES[intent][0] == agent_type
        )
        # Each parallel Agent owns its input and evidence container.
        branch = replace(req, hospital_intent=intent, message=_ROLES[intent][3], citations=[],
                         retrieval_status="not_run", supporting_intents=(), branches={})
        req.branches[agent_type] = branch
        return await super()._execute(branch, agent_type)


class _GuideComposer:
    async def compose(self, req, responses):
        catalog, details = {}, []
        for response in responses:
            catalog.update({key: item for key, item in response.reply_materials.get("catalog", {}).items()
                            if item["kind"] == "policy"})
            details.extend(response.generation_details)
        complete = all(response.response_complete and response.success for response in responses)
        complete = complete and all(branch.retrieval_status == "matched" for branch in req.branches.values())
        payload = {"format": PROTOCOL, "summary": req.trusted_message or ("" if catalog else _NO_GUIDES),
                   "policy_refs": list(catalog)}
        text, validation = render_reply(json.dumps(payload, ensure_ascii=False), {"catalog": catalog},
                                        protocol_required=True)
        complete = complete and validation["protocol_valid"]
        details.append({"stage": "composer", "stop_reason": "end_turn", "output_validation": validation})
        return ComposedText(text, response_complete=complete, stop_reason="end_turn", generation_details=details)


class _GuideTransport:
    """Feed the existing Agent SDK protocol with fixed retrieval and grounded rendering."""

    def __init__(self):
        self.messages = self

    async def create(self, *, messages, **_):
        last = messages[-1]["content"]
        if isinstance(last, str):
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[{"type": "tool_use", "id": "hospital_guide", "name": _TOOL, "input": {}}],
            )

        outcome = json.loads(next(block["content"] for block in last if block["type"] == "tool_result"))
        docs = outcome.get("results", [])
        # The retrieved documents and precomputed business text are the only sources of user-facing prose.
        references = materials({"policy_evidence": docs})["catalog"]
        payload = {
            "format": PROTOCOL,
            "summary": outcome.get("message") or ("" if docs else _NO_GUIDES),
            "policy_refs": list(references),
        }
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        )


class HospitalAgents:
    def __init__(self, retrieve=None, *, retrieval_backend="lexical", deepseek_client=None,
                 deepseek_model="deepseek-flash"):
        self._retrieve = retrieve if retrieve is not None else retrieve_guidance
        self._retrieval_backend = retrieval_backend
        self._deepseek_client = deepseek_client
        self._deepseek_model = deepseek_model
        transport = _GuideTransport()

        agents = {}
        for role, _, label, mission in _ROLES.values():
            if role in agents:
                continue
            profile = AgentProfile(
                role=label, mission=mission, workflow=("检索指南", "校验引用"),
                input_contract=("模拟预约任务", "已验证的当前流程条件"),
                output_contract=("来源原文",), tool_scope=(_TOOL,), temperature=0, max_tokens=512,
            )
            agent = _HospitalAgent(transport, "hospital-local", profile=profile)
            agent.agent_type = role
            agent.set_shared_tools({_TOOL: make_tool(_TOOL, "检索模拟预约指南", {}, self._retrieve_tool)})
            agents[role] = agent
        self._orchestrator = _HospitalOrchestrator(agents.values())

    @property
    def chat_provider(self):
        return "local_deterministic" if self._deepseek_client is None else "deepseek"

    async def interpret(self, question, context, *, catalog, history=None, today=None, rule_patch=None, rule_error=None,
                        pending_time=False):
        plan = interpret_hospital_chat(
            question, context, catalog=catalog, history=history, today=today,
            rule_patch=rule_patch, rule_error=rule_error, pending_time=pending_time,
        )
        if self._deepseek_client is None or not plan.model_candidates:
            return plan
        safe_inputs = {"candidates": plan.model_candidates, "terms": public_intent_terms(question),
                       "local_pattern": plan.intent,
                       "local_embedding": plan.trace["embedding"],
                       "recent_topics": _safe_recent_topics((history or {}).get("summaries", []))}
        output, trace = await self._query_deepseek(_INTENT_PROMPT, safe_inputs, max_tokens=80)
        intent = output.get("intent") if output is not None and set(output) == {"intent"} else None
        if intent in plan.model_candidates:
            trace["status"] = "ok"
        else:
            intent = plan.intent
        trace = {**trace, "stage": "intent"}
        return plan.with_intent(intent, trace)

    async def _retrieve_tool(self, req, _args):
        try:
            raw = await asyncio.to_thread(self._retrieve, req.question, req.hospital_intent)
            if inspect.isawaitable(raw):
                raw = await raw
            docs = [get_guide(item["id"]) for item in raw]
            docs = [doc for doc in docs if doc is not None]
            canonical = {doc["id"]: doc for doc in docs}
            req.citations = list(canonical.values())
        except (TypeError, KeyError, ValueError, RuntimeError):
            req.retrieval_status = "unavailable"
            return {"success": False, "message": req.trusted_message, "error": "guide_retrieval_unavailable"}

        req.retrieval_status = "matched" if docs else "empty"
        return {
            "success": bool(docs),
            "message": req.trusted_message,
            "results": [{**doc, "content": doc["text"]} for doc in req.citations],
        }

    async def run(self, intent, *, question="", context=None, message=None, history=None, supporting_intents=()):
        _, _, role, task = _ROLES[intent]
        support = tuple(x for x in supporting_intents if x in _ROLES and _ROLES[x][0] != _ROLES[intent][0])
        req = _HospitalRequest(
            message=task, user_id="hospital-demo", conv_id="hospital-demo",
            context=json.dumps(context, ensure_ascii=False) if context else "", history=history,
            intent=IntentCategory.QUERY, intent_group="hospital", urgency=UrgencyLevel.LOW,
            hospital_intent=intent, question=question, trusted_message=message, supporting_intents=support,
        )
        result = await self._orchestrator.run(req)
        agent_name = _ROLE_NAMES[result.agent_type]
        answer = result.response if message is None or support else message
        branches = list(req.branches.values()) or [req]
        docs = {doc["id"]: doc for branch in branches for doc in branch.citations}
        citations = list(docs.values()) if result.response_complete or req.branches else []
        required_sources = [branch.citations[0]["id"] for branch in branches if branch.citations]
        trace = [
            {"stage": "route", "intent": intent, "agent": agent_name,
             "primary_agent": _ROLE_NAMES[result.primary_agent or result.agent_type],
             "supporting_agents": [_ROLE_NAMES[agent] for agent in result.supporting_agents],
             "actual_agents": [_ROLE_NAMES[agent] for agent in result.agent_types],
             "runtime": "echomind_agent_orchestrator", "provider": "local_deterministic",
             "model_calls": 0, "request_id": result.request_id},
            *({"stage": "retrieve", "backend": self._retrieval_backend, "status": branch.retrieval_status,
               "intent": branch.hospital_intent, "agent": _ROLE_NAMES[_ROLES[branch.hospital_intent][0]],
               "source_ids": [doc["id"] for doc in branch.citations]} for branch in branches),
            *({"stage": "tool", "agent": _ROLE_NAMES[AgentType(tool["agent_type"])], "name": tool["tool_name"],
               "success": tool["success"] and tool["result_success"] is not False,
               "latency_ms": tool["latency_ms"]} for tool in result.tool_traces),
            {"stage": "protocol", "status": result.protocol_status,
             "response_complete": result.response_complete},
        ]
        if req.branches:
            trace.append({"stage": "composer", "status": "ok" if result.response_complete else "partial",
                          "provider": "local_deterministic", "primary_agent": trace[0]["primary_agent"],
                          "supporting_agents": trace[0]["supporting_agents"],
                          "response_complete": result.response_complete, "source_ids": list(docs),
                          "intent_count": len(branches), "model_calls": 0})
        if (self._deepseek_client is not None and result.response_complete and message is None and question and citations
                and not outside_hospital_scope(question) and all(doc["id"] != "scope" for doc in citations)):
            terms = public_intent_terms(question)
            if terms:
                answer, citations, model_trace = await self._deepseek_guidance(
                    role, intent, terms, context or {}, answer, citations,
                    required_sources, _safe_recent_topics(history),
                )
                trace.append(model_trace)
        return {
            "agent": agent_name,
            "message": answer,
            "citations": citations,
            "trace": trace,
        }

    async def _deepseek_guidance(self, role, intent, terms, context, fallback, citations,
                                 required_sources, prior_topics):
        source = materials({"policy_evidence": [{**doc, "content": doc["text"]} for doc in citations]})
        catalog = source["catalog"]
        openings = ({_GUIDANCE_LEADS[key] for key in required_sources if key in _GUIDANCE_LEADS}
                    or {_GUIDANCE_LEADS[intent]})
        input_data = {
            "role": role,
            "intent": intent,
            "matched_terms": terms,
            "context": {
                field: labels[value] for field, labels in (("campus", CAMPUSES), ("department", DEPARTMENTS))
                if (value := context.get(field)) in labels
            },
            "recent_topics": prior_topics,
            "required_source_ids": required_sources,
            "allowed_openings": sorted(openings),
            "source_references": {key: item["quote"] for key, item in catalog.items()},
            "reference_source_ids": {key: item["source_id"] for key, item in catalog.items()},
        }
        output, trace = await self._query_deepseek(_GUIDANCE_PROMPT, input_data, max_tokens=256)
        if (not isinstance(output, dict) or set(output) != {"format", "summary", "policy_refs"}
                or not isinstance(opening := output["summary"], str) or opening and opening not in openings
                or not isinstance(refs := output["policy_refs"], list) or not refs
                or any(not isinstance(ref, str) or ref not in catalog for ref in refs)):
            return fallback, citations, trace
        selected = list(dict.fromkeys(catalog[ref]["source_id"] for ref in refs))
        if set(required_sources) - set(selected):
            return fallback, citations, trace
        raw = json.dumps(output, ensure_ascii=False)
        answer, validation = render_reply(raw, source, protocol_required=True)
        if not validation["protocol_valid"]:
            return fallback, citations, trace
        trace["status"] = "ok"
        sources = {doc["id"]: doc for doc in citations}
        return answer, [sources[key] for key in selected], trace

    async def _query_deepseek(self, prompt, data, *, max_tokens):
        trace = {"stage": "model", "provider": "deepseek", "model": self._deepseek_model,
                 "status": "unavailable", "model_calls": 1, "stop_reason": None}
        try:
            response = await self._deepseek_client.messages.create(
                model=self._deepseek_model, max_tokens=max_tokens, temperature=0,
                system=prompt, extra_body={"thinking": {"type": "disabled"}},
                messages=[{"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
            )
        except (APIError, TimeoutError) as exc:
            trace["error_type"] = type(exc).__name__
            if isinstance(status_code := getattr(exc, "status_code", None), int):
                trace["http_status"] = status_code
            return None, trace

        trace["stop_reason"] = stop_reason = getattr(response, "stop_reason", None)
        usage = getattr(response, "usage", None)
        if usage is not None:
            trace["usage"] = {name: count for name in ("input_tokens", "output_tokens")
                              if isinstance(count := getattr(usage, name, None), int)}
        if stop_reason != "end_turn":
            trace["status"] = "truncated" if stop_reason == "max_tokens" else "invalid_response"
            return None, trace

        trace["status"] = "invalid_response"
        raw = extract_text_content(getattr(response, "content", None))
        try:
            output = json.loads(raw, object_pairs_hook=_unique_keys)
        except ValueError:
            return None, trace
        return (output if isinstance(output, dict) else None), trace


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate model output key")
    return result


def _safe_recent_topics(history):
    topics = []
    for item in history or []:
        value = item.get("intent")
        if not isinstance(value, str):
            value = item.get("content", "").removeprefix("历史预约摘要。").split("。", 1)[0]
        if value in _ROLES and value not in topics:
            topics.append(value)
    return topics[:4]

"""Hospital roles on EchoMind's existing orchestrator and bounded tool loop."""

import asyncio
import inspect
import json
from collections import deque
from dataclasses import dataclass, field, replace
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

from anthropic import APIError

from agents.agent_orchestrator import (
    AgentOrchestrator, AgentProfile, AgentType, BaseAgent, ComposedText, Request, RoutingDecision,
)
from agents.reply_sections import PROTOCOL, materials, render_reply
from agents.tools import make_tool
from core.intent_recognizer import IntentCategory, UrgencyLevel
from core.llm_utils import extract_text_content
from core.role_executor import role_runner
from evaluation.routing_policy.hospital import ROLES as JOURNAL_ROLES, record_route, select_route
from workflows.hospital_booking import CAMPUSES, DEPARTMENTS
from workflows.hospital_language import can_reroute_guide, interpret_hospital_chat, outside_hospital_scope, public_intent_terms
from workflows.hospital_navigation import MCPGuideResult, get_guide, guide_rewrite_candidates, retrieve_guidance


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
_MEMORY_CONDITIONS = {"campus": CAMPUSES, "department": DEPARTMENTS}
_MEMORY_CONDITION_INTENTS = {"navigation", "availability", "booking", "reschedule", "visit"}
_MEMORY_RECORD_LIMIT = 3
_MEMORY_OBSERVATION_LIMIT = 32
_MEMORY_PROMPT = (
    "administrative_memory 里的历史和偏好只用于理解提问，当前条件、预约状态和号源只能依据本轮已核对的信息。"
)
_GUIDANCE_PROMPT = (
    "你是模拟医院的预约指南助手。结合任务、已选条件、近期行政话题和匹配词，从 source_references 中选出"
    "直接回答问题的编号。每项不同的任务都要覆盖，保留规则条件和步骤顺序。只输出一个 JSON 对象，"
    f'格式为 {{"format":"{PROTOCOL}","summary":"","policy_refs":["原文编号"]}}。'
    "可从 allowed_openings 选择一句适用的开头作为 summary，也可留空。只能引用已给出的编号。"
)
_INTENT_PROMPT = (
    '你是模拟预约意图仲裁器。依据候选任务、公开触发词和本地分数选一个最可能的任务，只输出 '
    '{"intent":"候选任务","confidence":0.9}。confidence 是 0 到 1 的置信度。'
    '对已经确认的预约换时段优先选择 reschedule。这里不修改查询条件、预约状态，也不做分诊。'
)
_RETRIEVAL_PROMPT = (
    '你是示例医院的只读指南检索器。把给出的公开触发词映射到 guide_candidates 的指南编号，按相关度排序。'
    '第一个编号会作为标准查询改写，其余编号只用于重排。只输出 {"guide_order":["编号"]}，'
    '至少一个、最多三个编号，使用给出的编号，不能添加查询文本。'
)


@dataclass
class _HospitalRequest(Request):
    hospital_intent: str = "navigation"
    question: str = ""
    trusted_message: str | None = None
    citations: list[dict] = field(default_factory=list)
    retrieval_status: str = "not_run"
    retrieval_intents: tuple[str, ...] = ()
    exact_queries: bool = False
    retrieval_evidence: list[dict] = field(default_factory=list)
    retrieval_model_order: tuple[str, ...] = ()
    supporting_intents: tuple[str, ...] = ()
    branches: dict = field(default_factory=dict)
    skill_prompt: str = ""
    skills: tuple[str, ...] = ()
    executor: str | None = None
    executor_role: str | None = None
    route_peer: AgentType | None = None
    route_confidence: float = 1.0
    document_intents: tuple[str, ...] = ()
    administrative_memory: dict = field(default_factory=dict)


class _HospitalAgent(BaseAgent):
    system_prompt = "只处理模拟医院的行政预约指南。号源和预约状态以预约服务为准。"

    def __init__(self, *args, integrated=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._runner = role_runner() if integrated else None

    async def _call_llm(self, req):
        req.executor_role = _ROLE_NAMES[self.agent_type]
        if self._runner is not None:
            req.executor = "langchain"
            return await self._runner(self, req)
        req.executor = "native"
        return await super()._call_llm(req)

    def _build_system_prompt(self, req):
        if self._skill_manager is not None:
            safe_terms = " ".join(public_intent_terms(req.question))
            req.skill_prompt = self._skill_manager.prompt_for(
                f"{req.message} {safe_terms}", f"hospital_{_ROLE_NAMES[self.agent_type]}",
            )
            req.skills = tuple(skill.name for skill in self._skill_manager.skills
                               if f"\n### {skill.name}\n" in req.skill_prompt)
        return "\n\n".join(part for part in (self.system_prompt, req.skill_prompt,
                              _MEMORY_PROMPT if req.administrative_memory else "") if part)

    def _build_role_packet(self, req):
        return json.dumps({
            "role": self.profile.role,
            "intent": req.hospital_intent,
            "recent_topics": _safe_recent_topics(req.history),
            **({"administrative_memory": req.administrative_memory} if req.administrative_memory else {}),
        }, ensure_ascii=False)


class _HospitalOrchestrator(AgentOrchestrator):
    def __init__(self, agents, *, integrated):
        # The shared run/dispatch path uses the domain pool without constructing the retail SDK or routing journal.
        self._routing_journal = self._graph_runner = None
        if integrated:
            from agents.graph_orchestrator import run_graph

            self._graph_runner = run_graph
        self._recent_tool_traces = deque(maxlen=200)
        self._pool = {agent.agent_type: [agent] for agent in agents}
        self._composer = _GuideComposer()

    def _route_decision(self, req):
        role = req.route_peer or _ROLES[req.hospital_intent][0]
        supporting = list(dict.fromkeys(
            _ROLES[intent][0] for intent in req.supporting_intents if _ROLES[intent][0] != role
        ))
        reason = "低明确度指南改由可用角色处理" if req.route_peer is not None else "门诊预约场景路由"
        return RoutingDecision(primary_agent=role, supporting_agents=supporting, reason=reason,
                               confidence=req.route_confidence)

    def _prepare_branch(self, req, agent_type):
        if not req.supporting_intents:
            return req
        intents = tuple(intent for intent in (req.hospital_intent, *req.supporting_intents)
                        if _ROLES[intent][0] == agent_type)
        intent = intents[0]
        # Each parallel Agent owns its input and evidence container.
        branch = replace(req, hospital_intent=intent, message=_ROLES[intent][3], citations=[],
                         retrieval_status="not_run", retrieval_intents=intents, retrieval_evidence=[],
                         retrieval_model_order=(),
                         supporting_intents=(), branches={}, skill_prompt="", skills=(),
                         executor=None, executor_role=None,
                         administrative_memory=_branch_memory(req.administrative_memory, intents))
        req.branches[agent_type] = branch
        return branch

    async def _execute(self, req, agent_type):
        return await super()._execute(self._prepare_branch(req, agent_type), agent_type)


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
        blocks = last if isinstance(last, list) else []
        outcome_block = next((block for block in blocks if block["type"] == "tool_result"), None)
        if outcome_block is None:
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[{"type": "tool_use", "id": "hospital_guide", "name": _TOOL, "input": {}}],
            )

        outcome = json.loads(outcome_block["content"])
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
    accepts_administrative_memory = True

    def __init__(self, retrieve=None, *, retrieval_backend="lexical", deepseek_client=None,
                 deepseek_model="deepseek-flash", role_models=None, integrated=False, skill_manager=None,
                 routing_journal=None, managed_documents=False):
        self.integrated = integrated
        self._retrieve = retrieve if retrieve is not None else retrieve_guidance
        self._retrieval_backend = retrieval_backend
        self._deepseek_client = deepseek_client
        self._deepseek_model = deepseek_model
        self._role_models = dict(role_models or {})
        self._provider_backend = "langchain" if integrated else "native"
        self._provider_create = None
        if integrated and deepseek_client is not None:
            from core.langchain_backend import LangChainAgentBackend

            self._provider_create = LangChainAgentBackend(deepseek_client).create
        self.model_available = None
        self.role_model_allowed = None
        self.route_role_scores = None
        self._hospital_journal = routing_journal
        self._managed_documents = managed_documents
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
            agent = _HospitalAgent(transport, "hospital-local", profile=profile, integrated=integrated,
                                   skill_manager=skill_manager)
            agent.agent_type = role
            agent.set_shared_tools({_TOOL: make_tool(_TOOL, "检索模拟预约指南", {}, self._retrieve_tool)})
            agents[role] = agent
        self._orchestrator = _HospitalOrchestrator(agents.values(), integrated=integrated)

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
        memory = _administrative_context(history, plan.model_candidates, include_profile=False)
        safe_inputs = {"candidates": plan.model_candidates, "terms": public_intent_terms(question),
                       "local_pattern": plan.trace["candidate_rule"],
                       "local_embedding": plan.trace["candidate_embedding_scores"],
                       "recent_topics": _safe_recent_topics((history or {}).get("summaries", [])),
                       **({"administrative_memory": memory} if memory else {})}
        prompt = f"{_INTENT_PROMPT}\n\n{_MEMORY_PROMPT}" if memory else _INTENT_PROMPT
        output, trace = await self._query_deepseek(prompt, safe_inputs, max_tokens=80,
                                                   agent="intent", purpose="intent")
        if trace["model_calls"]:
            trace.update(_memory_trace(memory))
        trace["stage"] = "intent"
        if output is not None and set(output) in ({"intent"}, {"intent", "confidence"}):
            intent, confidence = output.get("intent"), output.get("confidence", 1.0)
            if intent in plan.model_candidates and type(confidence) in {float, int} and 0 <= confidence <= 1:
                return plan.with_model_vote(intent, confidence, {**trace, "status": "ok"})
        return plan.with_intent(plan.intent, trace)

    async def _retrieve_one(self, req, intent, *, exact):
        evidence = {"stage": "retrieve", "backend": self._retrieval_backend, "intent": intent,
                    "agent": req.executor_role or _ROLE_NAMES[_ROLES[intent][0]]}
        try:
            options = {"model_order": req.retrieval_model_order} if req.retrieval_model_order else {}
            if exact and self._retrieval_backend == "mcp-stdio":
                options["exact"] = True
            if self._managed_documents:
                options["include_documents"] = intent in req.document_intents
            if exact and self._retrieve is retrieve_guidance:
                raw = [get_guide(intent)]
            else:
                raw = await asyncio.to_thread(self._retrieve, req.question, intent, **options)
                if inspect.isawaitable(raw):
                    raw = await raw
            if isinstance(raw, MCPGuideResult):
                evidence.update(query_count=raw.query_count, reranked=raw.reranked, model_reranked=raw.model_reranked)
                docs = raw.citations
            else:
                docs = [get_guide(item["id"]) for item in raw]
                docs = [doc for doc in docs if doc is not None and (not exact or doc["id"] == intent)]
        except (TypeError, KeyError, ValueError, RuntimeError):
            return [], {**evidence, "status": "unavailable", "source_ids": []}
        return docs, {**evidence, "status": "matched" if docs else "empty",
                      "source_ids": [doc["id"] for doc in docs]}

    async def _retrieve_tool(self, req, _args):
        intents = req.retrieval_intents or (req.hospital_intent,)
        results = await asyncio.gather(*(self._retrieve_one(req, intent, exact=req.exact_queries)
                                         for intent in intents))
        req.retrieval_evidence = [evidence for _, evidence in results]
        canonical = {doc["id"]: doc for docs, _ in results for doc in docs}
        req.citations = list(canonical.values())
        req.retrieval_status = (
            "matched" if all(item["status"] == "matched" for item in req.retrieval_evidence)
            else "partial" if req.citations
            else "unavailable" if any(item["status"] == "unavailable" for item in req.retrieval_evidence)
            else "empty"
        )
        return {
            "success": bool(req.citations),
            "message": req.trusted_message,
            "results": [{**doc, "content": doc["text"]} for doc in req.citations],
            **({"error": "guide_retrieval_unavailable"} if not req.citations else {}),
        }

    async def run(self, intent, *, question="", context=None, message=None, history=None, supporting_intents=(),
                  allow_retrieval_model=True, administrative_memory=None):
        _, public_role, role, task = _ROLES[intent]
        support = tuple(dict.fromkeys(x for x in supporting_intents if x in _ROLES and x != intent))
        eligible = not support and message is None and can_reroute_guide(question, intent)
        scores = self.route_role_scores() if eligible and self.route_role_scores is not None else {}
        features = {"intent": intent, "supporting_intents": support, "eligible": eligible,
                    "penalties": {name: score for name, score in scores.items() if name in JOURNAL_ROLES}}
        selection = select_route(**features)
        peer = None
        if selection["primary"] != public_role:
            peer = AgentType.TECHNICAL
            public_role, role = _ROLES["availability"][1:3]
        scope_allowed = not outside_hospital_scope(question)
        guide_only = self._deepseek_client is not None and message is None and scope_allowed
        memory = _administrative_context(administrative_memory, (intent, *support)) if scope_allowed else {}
        recent_topics = _safe_recent_topics(history) if scope_allowed else []
        current_conditions = _safe_conditions(context)
        terms = public_intent_terms(question) if guide_only else []
        model_order, retrieval_model = (), None
        if terms and allow_retrieval_model and not support and self._retrieval_backend == "mcp-stdio":
            candidates = guide_rewrite_candidates(question, intent)
            if candidates:
                model_order, retrieval_model = await self._plan_retrieval(candidates, terms, public_role)
        req = _HospitalRequest(
            message=task, user_id="hospital-demo", conv_id="hospital-demo",
            context=json.dumps(current_conditions, ensure_ascii=False) if current_conditions else "",
            history=[{"role": "assistant", "content": topic} for topic in recent_topics],
            administrative_memory=memory,
            intent=IntentCategory.QUERY, intent_group="hospital", urgency=UrgencyLevel.LOW,
            hospital_intent=intent, question=question, trusted_message=message, supporting_intents=support,
            retrieval_model_order=model_order, route_peer=peer, request_id=str(uuid4()),
            exact_queries=bool(support), route_confidence=selection["confidence"],
            document_intents=(intent, *support) if message is None else support,
        )
        result = await self._orchestrator.run(req)
        agent_name = _ROLE_NAMES[result.agent_type]
        answer = result.response if message is None or support else message
        branches = list(req.branches.values()) or [req]
        retrieval = [item for branch in branches for item in branch.retrieval_evidence]
        all_guides_found = all(item["status"] == "matched" for item in retrieval)
        complete = result.response_complete and (all_guides_found or (message is not None and not support))
        if support and not all_guides_found:
            answer += "\n\n部分问题暂时没有查到可核对的指南。"
        docs = {doc["id"]: doc for branch in branches for doc in branch.citations}
        citations = list(docs.values()) if complete or req.branches else []
        required_sources = list(dict.fromkeys(item["source_ids"][0] for item in retrieval if item["source_ids"]))
        trace = [
            {"stage": "route", "intent": intent, "agent": agent_name,
             "primary_agent": _ROLE_NAMES[result.primary_agent or result.agent_type],
             "supporting_agents": [_ROLE_NAMES[agent] for agent in result.supporting_agents],
             "actual_agents": [_ROLE_NAMES[agent] for agent in result.agent_types],
             "routing_reason": result.routing_reason, "routing_confidence": result.routing_confidence,
             "runtime": "echomind_agent_orchestrator", "provider": "local_deterministic",
             "orchestration_backend": "langgraph" if self._orchestrator._graph_runner is not None else "native",
             "execution_backend": next((branch.executor for branch in branches if branch.executor is not None), None),
             "skills": list(dict.fromkeys(skill for branch in branches for skill in branch.skills)),
             "model_calls": 0, "request_id": result.request_id, **_memory_trace(memory)},
            *([retrieval_model] if retrieval_model is not None else []),
            *retrieval,
            *({"stage": "tool", "agent": _ROLE_NAMES[AgentType(tool["agent_type"])], "name": tool["tool_name"],
               "success": tool["success"] and tool["result_success"] is not False,
               "latency_ms": tool["latency_ms"]} for tool in result.tool_traces),
            {"stage": "protocol", "status": result.protocol_status,
             "response_complete": complete, "stop_reason": result.stop_reason},
        ]
        if len(branches) > 1:
            trace.append({"stage": "composer", "status": "ok" if complete else "partial",
                          "provider": "local_deterministic", "primary_agent": trace[0]["primary_agent"],
                          "supporting_agents": trace[0]["supporting_agents"],
                          "response_complete": complete, "source_ids": list(docs),
                          "intent_count": 1 + len(support), "model_calls": 0})
        if (terms and complete and citations and all(doc["id"] != "scope" and "version" not in doc for doc in citations)
                and (retrieval_model is None or retrieval_model["status"] == "ok")):
            answer, citations, model_trace = await self._deepseek_guidance(
                role, intent, terms, current_conditions, answer, citations,
                required_sources, recent_topics, memory,
                "\n\n".join(dict.fromkeys(branch.skill_prompt for branch in branches if branch.skill_prompt)),
                public_role,
            )
            trace.append(model_trace)
        record_route(self._hospital_journal, result.request_id, features, trace[0], complete=complete,
                     truncated=any(item.get("stop_reason") == "max_tokens" for item in trace))
        return {
            "agent": agent_name,
            "message": answer,
            "citations": citations,
            "trace": trace,
        }

    async def _plan_retrieval(self, candidates, terms, role):
        output, trace = await self._query_deepseek(
            _RETRIEVAL_PROMPT, {"guide_candidates": candidates, "matched_terms": terms},
            max_tokens=80, agent=role, purpose="retrieve",
        )
        order = output.get("guide_order") if output is not None and set(output) == {"guide_order"} else None
        if (isinstance(order, list) and 1 <= len(order) <= 3
                and all(isinstance(item, str) and item in candidates for item in order)
                and len(set(order)) == len(order)):
            return tuple(order), {**trace, "status": "ok"}
        return (), trace

    async def _deepseek_guidance(self, role, intent, terms, context, fallback, citations,
                                 required_sources, prior_topics, memory, skill_prompt, public_role):
        source = materials({"policy_evidence": [{**doc, "content": doc["text"]} for doc in citations]})
        catalog = source["catalog"]
        openings = ({_GUIDANCE_LEADS[key] for key in required_sources if key in _GUIDANCE_LEADS}
                    or {_GUIDANCE_LEADS[intent]})
        input_data = {
            "role": role,
            "intent": intent,
            "matched_terms": terms,
            "context": context,
            "recent_topics": prior_topics,
            **({"administrative_memory": memory} if memory else {}),
            "required_source_ids": required_sources,
            "allowed_openings": sorted(openings),
            "source_references": {key: item["quote"] for key, item in catalog.items()},
            "reference_source_ids": {key: item["source_id"] for key, item in catalog.items()},
        }
        prompt = "\n\n".join(part for part in (_GUIDANCE_PROMPT, skill_prompt, _MEMORY_PROMPT if memory else "") if part)
        output, trace = await self._query_deepseek(prompt, input_data, max_tokens=256,
                                                   agent=public_role, purpose="answer")
        if trace["model_calls"]:
            trace.update(_memory_trace(memory))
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

    async def _query_deepseek(self, prompt, data, *, max_tokens, agent, purpose):
        model = self._role_models.get(agent, self._deepseek_model)
        trace = {"stage": "model", "provider": "deepseek", "model": model,
                 "backend": self._provider_backend, "agent": agent, "purpose": purpose,
                 "status": "unavailable", "model_calls": 1, "stop_reason": None}
        if self.model_available is not None and not self.model_available() or (
            self.role_model_allowed is not None and not self.role_model_allowed(agent)
        ):
            trace.update(status="monitor_fallback", model_calls=0, duration_ms=0.0)
            return None, trace
        started = monotonic()
        try:
            create = self._provider_create or self._deepseek_client.messages.create
            response = await create(
                model=model, max_tokens=max_tokens, temperature=0,
                system=prompt, extra_body={"thinking": {"type": "disabled"}},
                messages=[{"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
            )
        except (APIError, TimeoutError) as exc:
            trace["error_type"] = type(exc).__name__
            if isinstance(status_code := getattr(exc, "status_code", None), int):
                trace["http_status"] = status_code
            return None, trace
        finally:
            trace["duration_ms"] = round((monotonic() - started) * 1000, 2)

        trace["stop_reason"] = stop_reason = getattr(response, "stop_reason", None)
        usage = getattr(response, "usage", None)
        if usage is not None:
            provider_tokens = usage.get if isinstance(usage, dict) else lambda name: getattr(usage, name, None)
            trace["usage"] = {name: count for name in ("input_tokens", "output_tokens")
                              if isinstance(count := provider_tokens(name), int)}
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
        if not isinstance(item, dict):
            continue
        value = item.get("intent")
        if not isinstance(value, str):
            content = item.get("content", "")
            if not isinstance(content, str):
                continue
            value = content.removeprefix("历史预约摘要。").split("。", 1)[0]
        if value in _ROLES and value not in topics:
            topics.append(value)
    return topics[:4]


def _safe_conditions(context):
    if not isinstance(context, dict):
        return {}
    return {name: labels[value] for name, labels in _MEMORY_CONDITIONS.items()
            if isinstance(value := context.get(name), str) and value in labels}


def _administrative_context(admin, intents, *, include_profile=True):
    if not isinstance(admin, dict):
        return {}
    summaries = []
    for item in admin.get("summaries", []):
        if not isinstance(item, dict) or item.get("intent") not in intents:
            continue
        actions = item.get("actions")
        dialogue = isinstance(actions, (list, tuple)) and "discuss_guide" in actions
        entry = {"intent": item["intent"], "source": "dialogue" if dialogue else "operation",
                 **_safe_conditions(item.get("context"))}
        if entry not in summaries:
            summaries.append(entry)
        if len(summaries) == _MEMORY_RECORD_LIMIT:
            break
    result = {"related_summaries": summaries} if summaries else {}
    if not include_profile:
        return result
    profile = admin.get("profile")
    if not isinstance(profile, dict) or profile.get("active") is not True:
        return result
    preferences = {}
    fields = dict(_MEMORY_CONDITIONS) if _MEMORY_CONDITION_INTENTS.intersection(intents) else {}
    fields["intent"] = {intent: intent for intent in intents}
    generated = profile.get("generated")
    if not isinstance(generated, dict):
        return result
    for name, labels in fields.items():
        item = generated.get(name)
        if not isinstance(item, dict):
            continue
        value, count = item.get("value"), item.get("observations")
        if (isinstance(value, str) and value in labels and type(count) is int
                and 2 <= count <= _MEMORY_OBSERVATION_LIMIT):
            preferences[name] = {"value": labels[value], "observations": count}
    if preferences:
        result["observed_preferences"] = preferences
    return result


def _branch_memory(memory, intents):
    summaries = [item for item in memory.get("related_summaries", []) if item["intent"] in intents]
    conditions_apply = bool(_MEMORY_CONDITION_INTENTS.intersection(intents))
    preferences = {
        name: item for name, item in memory.get("observed_preferences", {}).items()
        if (item["value"] in intents if name == "intent" else conditions_apply)
    }
    result = {"related_summaries": summaries} if summaries else {}
    if preferences:
        result["observed_preferences"] = preferences
    return result


def _memory_trace(memory):
    if not memory:
        return {}
    return {"memory_summary_count": len(memory.get("related_summaries", [])),
            "memory_profile_fields": sorted(memory.get("observed_preferences", {}))}

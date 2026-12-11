"""Hospital roles on EchoMind's existing orchestrator and bounded tool loop."""

import asyncio
import inspect
import json
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

from agents.agent_orchestrator import (
    AgentOrchestrator, AgentProfile, AgentType, BaseAgent, Request, RoutingDecision,
)
from agents.reply_sections import PROTOCOL, materials
from agents.tools import make_tool
from core.intent_recognizer import IntentCategory, UrgencyLevel
from workflows.hospital_navigation import get_guide, retrieve_guidance


_ROLES = {
    "navigation": (AgentType.GENERAL, "navigation", "门诊导航", "说明模拟院区与预约指南"),
    "availability": (AgentType.TECHNICAL, "availability", "号源查询", "解释模拟号源查询规则"),
    "booking": (AgentType.BILLING, "booking", "预约办理", "解释模拟确认预约规则"),
    "cancel": (AgentType.BILLING, "booking", "预约办理", "解释模拟取消预约规则"),
    "reschedule": (AgentType.BILLING, "booking", "预约办理", "解释模拟改期规则"),
}
_TOOL = "search_knowledge_base"
_NO_GUIDES = "暂时没有可核对的模拟预约指南。"


@dataclass
class _HospitalRequest(Request):
    hospital_intent: str = "navigation"
    question: str = ""
    trusted_message: str | None = None
    citations: list[dict] = field(default_factory=list)
    retrieval_status: str = "not_run"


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

    def _route_decision(self, req):
        role = _ROLES[req.hospital_intent][0]
        return RoutingDecision(primary_agent=role, reason="门诊预约场景路由", confidence=1.0)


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
    def __init__(self, retrieve=None, *, retrieval_backend="lexical"):
        self._retrieve = retrieve if retrieve is not None else retrieve_guidance
        self._retrieval_backend = retrieval_backend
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

    async def run(self, intent, *, question="", context=None, message=None, history=None):
        _, _, _, task = _ROLES[intent]
        req = _HospitalRequest(
            message=task, user_id="hospital-demo", conv_id="hospital-demo",
            context=json.dumps(context, ensure_ascii=False) if context else "", history=history,
            intent=IntentCategory.QUERY, intent_group="hospital", urgency=UrgencyLevel.LOW,
            hospital_intent=intent, question=question, trusted_message=message,
        )
        result = await self._orchestrator.run(req)
        agent_name = next(spec[1] for spec in _ROLES.values() if spec[0] == result.agent_type)
        trace = [
            {"stage": "route", "intent": intent, "agent": agent_name,
             "runtime": "echomind_agent_orchestrator", "provider": "local_deterministic",
             "model_calls": 0, "request_id": result.request_id},
            {"stage": "retrieve", "backend": self._retrieval_backend, "status": req.retrieval_status,
             "source_ids": [doc["id"] for doc in req.citations]},
            *({"stage": "tool", "agent": agent_name, "name": tool["tool_name"],
               "success": tool["success"] and tool["result_success"] is not False,
               "latency_ms": tool["latency_ms"]} for tool in result.tool_traces),
            {"stage": "protocol", "status": result.protocol_status,
             "response_complete": result.response_complete},
        ]
        return {
            "agent": agent_name,
            "message": message if message is not None else result.response,
            "citations": req.citations if result.response_complete else [],
            "trace": trace,
        }

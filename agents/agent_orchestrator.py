"""
亮点：多 Agent 路由与编排

核心问题：多 Agent 情况下如何做 Routing？

路由策略（三层决策）：
  1. 意图路由 —— 根据 IntentCategory 直接映射到专属 Agent
  2. 性能路由 —— 同类 Agent 有多个时，选成功率最高、延迟最低的
  3. 降级路由 —— 专属 Agent 不可用时，自动降级到 GeneralAgent

并行协作：
  - 复杂问题（如"技术问题 + 账单问题"）可同时派发给多个 Agent
  - 结果由 Orchestrator 合并后返回

升级机制：
  - Agent 置信度低于阈值 → 自动升级到更高级 Agent 或转人工
"""
import asyncio
import inspect
import json
import logging
import os
import time
import uuid
from collections import deque
from datetime import datetime
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from anthropic import AsyncAnthropic

from agents.policy_evidence import POLICY_EVIDENCE_CONTRACT, COMPOSER_EVIDENCE_CONTRACT
from agents.response_inputs import followup_contract, role_fact_packet, response_inputs, shared_fact_prompt
from agents.reply_sections import OUTPUT_CONTRACT, materials, merge_materials, render_reply, finalize_answer, protocol_status
from agents.assessment_basis import BusinessObservation
from agents.request_scope import RequestScope, routing_scope
from agents.tools import (
    AgentToolSpec,
    build_shared_rag_tools,
    billing_tools,
    escalation_tools,
    general_tools,
    technical_tools,
)
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from core.llm_utils import extract_text_content
from agents.request_messages import initial_messages
from core.general_executor import general_executor_name, general_runner
from core.role_executor import role_executor_name, role_runner
from core.agent_backend import agent_backend_name, make_agent_backend

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class AgentType(Enum):
    GENERAL   = "general"    # 通用客服
    TECHNICAL = "technical"  # 技术支持
    BILLING   = "billing"    # 账单/退款
    ESCALATION = "escalation" # 人工升级与交接


@dataclass(frozen=True)
class AgentProfile:

    role: str
    mission: str
    workflow: Tuple[str, ...]
    input_contract: Tuple[str, ...]
    output_contract: Tuple[str, ...]
    handoff_conditions: Tuple[str, ...] = ()
    tool_scope: Tuple[str, ...] = ()
    model: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 1024


def _env_float(name: str, default: float) -> float:
    """读取可选浮点配置；错误配置不应阻塞服务启动。"""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("忽略非法浮点配置 %s=%r", name, os.getenv(name))
        return default


def _env_int(name: str, default: int) -> int:
    """读取可选整数配置；错误配置不应阻塞服务启动。"""
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("忽略非法整数配置 %s=%r", name, os.getenv(name))
        return default


@dataclass
class AgentStats:
    """Agent 运行时统计，供 Monitor 和路由决策使用。"""
    total:     int   = 0
    success:   int   = 0
    total_ms:  float = 0.0
    monitor_penalty: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.total if self.total else 0.0

    def routing_score(self) -> float:
        """路由评分：成功率高、延迟低的 Agent 得分高。"""
        latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
        base_score = self.success_rate * 0.7 + latency_score * 0.3
        return base_score * max(0.0, 1.0 - self.monitor_penalty)


@dataclass
class AgentResponse:
    agent_type:  AgentType
    content:     str
    success:     bool
    confidence:  float = 1.0
    latency_ms:  float = 0.0
    escalate:    bool  = False   # 是否需要升级
    tools_used:  List[str] = field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)
    response_complete: bool = True
    truncated: bool = False
    stop_reason: Optional[str] = None
    generation_details: List[Dict[str, Any]] = field(default_factory=list)
    assessment_basis: Dict[str, Any] = field(default_factory=dict)
    reply_materials: Dict[str, Any] = field(default_factory=dict)



@dataclass
class AgentCallResult:
    """一次 LLM 调用的请求级结果，不在共享 Agent 实例上保存状态。"""
    content: str
    tools_used: List[str] = field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)
    response_complete: bool = True
    truncated: bool = False
    stop_reason: Optional[str] = None
    generation_details: List[Dict[str, Any]] = field(default_factory=list)
    assessment_basis: Dict[str, Any] = field(default_factory=dict)
    reply_materials: Dict[str, Any] = field(default_factory=dict)



class AgentCallError(RuntimeError):
    """保留失败前已经发生的工具调用，供请求 trace 记录。"""

    def __init__(self, message: str, tools_used: List[str], tool_traces: List[Dict[str, Any]]):
        super().__init__(message)
        self.tools_used = list(tools_used)
        self.tool_traces = list(tool_traces)


@dataclass
class Request:
    message:     str
    user_id:     str
    conv_id:     str
    context:     str = ""        # 来自 MemoryManager 的格式化上下文
    history:     Optional[List[Dict[str, str]]] = None  # 对话历史，传给意图识别
    entities:    Dict[str, List[str]] = field(default_factory=dict)
    intent:      Optional[IntentCategory] = None
    intent_group: Optional[str] = None
    urgency:     Optional[UrgencyLevel]   = None
    intent_confidence: float = 1.0
    request_id:  str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    billing_fields: Optional[Dict[str, Any]] = None  # 独立于当前消息实体，仅供账单核验


@dataclass
class OrchestratorResult:
    request_id:  str
    response:    str
    agent_type:  AgentType
    intent:      Optional[IntentCategory]
    escalated:   bool  = False
    latency_ms:  float = 0.0
    agent_types: List[AgentType] = field(default_factory=list)
    primary_agent: Optional[AgentType] = None
    supporting_agents: List[AgentType] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0
    protocol_status: str = "legacy_plain"
    response_complete: bool = True
    truncated: bool = False
    stop_reason: Optional[str] = None
    generation_details: List[Dict[str, Any]] = field(default_factory=list)
    routing_observation_id: Optional[str] = None



@dataclass
class RoutingDecision:
    """一次请求的结构化路由决策。"""
    primary_agent: AgentType
    supporting_agents: List[AgentType] = field(default_factory=list)
    reason: str = ""
    confidence: float = 0.0

    @property
    def agent_types(self) -> List[AgentType]:
        return [self.primary_agent] + self.supporting_agents

    @property
    def multi_agent(self) -> bool:
        return bool(self.supporting_agents)


# ── 基础 Agent ────────────────────────────────────────────────────────────────

class BaseAgent:
    """所有 Agent 的基类，封装 LLM 调用、角色契约和统计。"""

    agent_type: AgentType
    system_prompt: str
    profile: AgentProfile

    def __init__(
        self,
        client: AsyncAnthropic,
        model: str,
        skill_manager: Optional[Any] = None,
        profile: Optional[AgentProfile] = None,
    ):
        self._client = client
        self._backend_name = agent_backend_name()
        if self._backend_name == "langchain":
            make_agent_backend(client, self._backend_name)  # fail early if dependency is absent
        self.profile = profile or self.profile
        self._model  = self.profile.model or model
        self._skill_manager = skill_manager
        self.stats   = AgentStats()
        self._shared_tools: Dict[str, AgentToolSpec] = {}

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        """返回该角色真实可调用的工具白名单。"""
        return dict(self._shared_tools)

    def set_shared_tools(self, tools: Optional[Dict[str, AgentToolSpec]]) -> None:
        self._shared_tools = dict(tools or {})

    async def handle(self, req: Request) -> AgentResponse:
        t0 = time.monotonic()
        self.stats.total += 1
        try:
            call_result = await self._call_llm(req)
            ms = (time.monotonic() - t0) * 1000
            self.stats.success += int(call_result.response_complete)
            self.stats.total_ms += ms
            escalate = self._needs_escalation(call_result.content)
            return AgentResponse(
                agent_type=self.agent_type,
                content=display_completion(call_result.content, call_result.truncated),
                success=call_result.response_complete,
                response_complete=call_result.response_complete,
                truncated=call_result.truncated,
                stop_reason=call_result.stop_reason,
                generation_details=call_result.generation_details,
                assessment_basis=call_result.assessment_basis,
                reply_materials=call_result.reply_materials,
                latency_ms=ms,
                escalate=escalate,
                tools_used=call_result.tools_used,
                tool_traces=call_result.tool_traces,
            )
        except Exception as ex:
            ms = (time.monotonic() - t0) * 1000
            self.stats.total_ms += ms
            logger.error(f"{self.agent_type.value} 处理失败: {ex}")
            tools_used = ex.tools_used if isinstance(ex, AgentCallError) else []
            tool_traces = ex.tool_traces if isinstance(ex, AgentCallError) else []
            return AgentResponse(
                agent_type=self.agent_type,
                content="抱歉，处理您的请求时出现问题，请稍后重试。",
                success=False,
                latency_ms=ms,
                tools_used=list(tools_used),
                tool_traces=list(tool_traces),
                response_complete=False,
            )

    async def _call_llm(self, req: Request) -> AgentCallResult:
        messages = initial_messages(self, req)

        tools = self.get_tools()
        generation_details = []
        business_observations = []
        policy_documents: List[Dict[str, Any]] = []
        tools_used: List[str] = []
        tool_traces: List[Dict[str, Any]] = []
        try:
            for _ in range(3):
                request_kwargs: Dict[str, Any] = {
                    "model": self._model,
                    "max_tokens": self.profile.max_tokens,
                    "temperature": self.profile.temperature,
                    "system": self._build_system_prompt(req),
                    "messages": messages,
                }
                if tools:
                    request_kwargs["tools"] = [
                        {
                            "name": spec.name,
                            "description": spec.description,
                            "input_schema": spec.input_schema,
                        }
                        for spec in tools.values()
                    ]
                resp = await make_agent_backend(self._client, self._backend_name).create(**request_kwargs)
                stop_reason = getattr(resp, "stop_reason", None)
                generation_details.append({"stage": "agent", "agent_type": self.agent_type.value,
                    "backend": self._backend_name,
                    "stop_reason": stop_reason, "max_tokens": self.profile.max_tokens})
                current_inputs = response_inputs(req, tools, policy_documents, business_observations)
                reply_materials = current_inputs['reply_materials']
                raw_text = extract_text_content(resp.content)
                tool_uses = [block for block in (resp.content or []) if self._block_type(block) == "tool_use"]
                rendered, validation = render_reply(raw_text, reply_materials,
                    truncated=stop_reason=='max_tokens', protocol_required=not tool_uses)
                if tool_uses and stop_reason != 'max_tokens':
                    validation.update(protocol_status='tool_pending', protocol_valid=True)
                generation_details[-1]['raw_response_text'] = raw_text
                generation_details[-1]['output_validation'] = validation
                if stop_reason == "max_tokens":
                    # Never execute incomplete tool arguments or add a recovery call.
                    return AgentCallResult(rendered, list(tools_used),
                        list(tool_traces), response_complete=False, truncated=True,
                        stop_reason=stop_reason, generation_details=generation_details,
                        assessment_basis=current_inputs["assessment_basis"], reply_materials=reply_materials)
                tool_uses = [block for block in (resp.content or []) if self._block_type(block) == "tool_use"]
                if not tool_uses:
                    return AgentCallResult(
                        response_complete=validation["protocol_valid"], stop_reason=stop_reason,
                        assessment_basis=current_inputs["assessment_basis"], reply_materials=reply_materials,
                        generation_details=generation_details,
                        content=rendered,
                        tools_used=list(tools_used),
                        tool_traces=list(tool_traces),
                    )

                messages.append({"role": "assistant", "content": resp.content})
                tool_results = []
                for block in tool_uses:
                    name = self._block_value(block, "name")
                    tool_use_id = self._block_value(block, "id")
                    args = self._block_value(block, "input") or {}
                    spec = tools.get(name)
                    tool_t0 = time.monotonic()
                    call_success = True
                    result_success: Optional[bool] = None
                    error_text = ""
                    if spec is None:
                        call_success = False
                        result: Any = {"success": False, "error": f"工具不在 {self.agent_type.value} Agent 白名单中"}
                        error_text = result["error"]
                    else:
                        try:
                            self._validate_tool_input(spec, args)
                            result = spec.handler(req, args)
                            if inspect.isawaitable(result):
                                result = await result
                            if isinstance(result, BusinessObservation):
                                # Only an actual registered handler can return this typed object.
                                # Never promote user text, RAG documents or generic dictionary flags.
                                if result.tool_name == name:
                                    business_observations.append(result)
                                result = result.tool_result()
                            tools_used.append(name)
                            if isinstance(result, dict) and "success" in result:
                                result_success = bool(result.get("success"))
                        except Exception as ex:
                            call_success = False
                            logger.warning("Agent 工具 %s 执行失败: %s", name, ex)
                            error_text = str(ex)
                            result = {"success": False, "error": error_text}
                    tool_latency_ms = (time.monotonic() - tool_t0) * 1000
                    if not error_text and isinstance(result, dict):
                        error_text = str(result.get("error", "") or "")
                    tool_traces.append(
                        {
                            "agent_type": self.agent_type.value,
                            "tool_name": name,
                            "tool_use_id": tool_use_id,
                            "input": dict(args),
                            "success": call_success,
                            "result_success": result_success,
                            "latency_ms": round(tool_latency_ms, 1),
                            "cached": bool(result.get("cached")) if isinstance(result, dict) else False,
                            "reranked": bool(result.get("reranked")) if isinstance(result, dict) else False,
                            "error": error_text,
                        }
                    )
                    if (name == "search_knowledge_base" and call_success and
                            isinstance(result, dict) and result.get("success") and
                            isinstance(result.get("results"), list)):
                        policy_documents.extend(result["results"])
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    })
                if self.agent_type in (AgentType.GENERAL, AgentType.BILLING, AgentType.TECHNICAL):
                    tool_results.append({"type": "text", "text": "[共享回答输入]\n" + json.dumps(
                        response_inputs(req, tools, policy_documents, business_observations), ensure_ascii=False)})
                messages.append({"role": "user", "content": tool_results})

            raise AgentCallError(
                f"{self.agent_type.value} 工具调用超过最大轮数",
                tools_used,
                tool_traces,
            )
        except AgentCallError:
            raise
        except Exception as ex:
            raise AgentCallError(str(ex), tools_used, tool_traces) from ex

    @staticmethod
    def _block_type(block: Any) -> Optional[str]:
        if isinstance(block, dict):
            return block.get("type")
        return getattr(block, "type", None)

    @staticmethod
    def _block_value(block: Any, key: str) -> Any:
        if isinstance(block, dict):
            return block.get(key)
        return getattr(block, key, None)

    @staticmethod
    def _validate_tool_input(spec: AgentToolSpec, args: Any) -> None:
        if not isinstance(args, dict):
            raise ValueError("工具参数必须是 JSON 对象")
        schema = spec.input_schema
        for field_name in schema.get("required", []):
            if field_name not in args:
                raise ValueError(f"缺少必需参数: {field_name}")
        properties = schema.get("properties", {})
        unknown = set(args) - set(properties)
        if unknown and schema.get("additionalProperties") is False:
            raise ValueError(f"不允许的工具参数: {', '.join(sorted(unknown))}")
        type_map = {"string": str, "number": (int, float), "integer": int, "boolean": bool}
        for key, value in args.items():
            expected = properties.get(key, {}).get("type")
            if expected in type_map and not isinstance(value, type_map[expected]):
                raise ValueError(f"参数 {key} 类型错误，期望 {expected}")

    def _build_system_prompt(self, req: Request) -> str:
        """把角色契约和动态 Skills 拼入 system prompt。"""
        profile_prompt = (
            f"\n\n[角色契约]\n"
            f"角色：{self.profile.role}\n"
            f"职责：{self.profile.mission}\n"
            f"处理流程：{' -> '.join(self.profile.workflow)}\n"
            f"可用输入：{'；'.join(self.profile.input_contract)}\n"
            f"输出要求：{'；'.join(self.profile.output_contract)}\n"
            f"升级条件：{'；'.join(self.profile.handoff_conditions) or '无，按通用客服规则处理'}\n"
            f"允许的数据/工具范围：{'、'.join(self.profile.tool_scope) or '仅使用当前请求上下文'}\n"
            "不要声称执行了未提供的查询、修改或退款操作；缺少证据时明确说明需要核验。"
        )
        base_prompt = f"{self.system_prompt}{profile_prompt}\n\n{OUTPUT_CONTRACT}"
        if self._skill_manager is None:
            return base_prompt
        skill_prompt = self._skill_manager.prompt_for(req.message, self.agent_type.value)
        if not skill_prompt:
            return base_prompt
        return f"{base_prompt}\n\n[动态 Skills]\n{skill_prompt}"

    @staticmethod
    def _followup_contract(req: Request) -> Dict[str, Any]:
        return followup_contract(req)

    def _build_role_packet(self, req: Request) -> str:
        """给子 Agent 的确定性输入包；子类可补充领域字段。"""
        packet = {
            "agent_type": self.agent_type.value,
            "intent": req.intent.value if req.intent else None,
            "intent_group": req.intent_group,
            "urgency": req.urgency.name if req.urgency else None,
            "intent_confidence": round(req.intent_confidence, 4),
            "available_entities": req.entities or {},
        }
        if self.agent_type in (AgentType.GENERAL, AgentType.BILLING, AgentType.TECHNICAL):
            packet["entities_scope"] = "current_message_only"
            packet.update(role_fact_packet(req, self.get_tools()))
        return json.dumps(packet, ensure_ascii=False)

    def _needs_escalation(self, content: str) -> bool:
        """检测 Agent 是否建议升级（简单关键词检测）。"""
        keywords = ["转人工", "人工客服", "escalate", "specialist", "无法处理"]
        return any(kw in content for kw in keywords)


class GeneralAgent(BaseAgent):
    agent_type    = AgentType.GENERAL
    profile = AgentProfile(
        role="通用客服分诊与首轮接待",
        mission="快速回答基础问题，澄清不完整需求，并识别是否需要专业 Agent 或人工处理。",
        workflow=("复述诉求", "判断业务范围", "直接回答或补充必要信息", "仅按需说明有据操作或未知项"),
        input_contract=("用户待核验陈述", "非政策依据的助手历史/画像", "意图与紧急度", "检索政策原文及工具边界"),
        output_contract=("已覆盖子问题直接回答", "未覆盖子项单独说明", "只询问有依据的缺失字段", "仅按需说明有据操作和边界"),
        handoff_conditions=("实际权限/资金操作或授权核验", "复杂投诉或用户明确要求人工"),
        tool_scope=("search_knowledge_base", "inspect_request_context", "suggest_required_fields"),
        temperature=0.3,
        max_tokens=900,
    )
    system_prompt = (
        "你是 EchoMind 智能客服。友好、简洁地回答用户问题。"
        "如果问题超出你的能力范围，明确说明并建议转接专业客服。"
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._executor_name = general_executor_name()
        if self._executor_name == 'langchain':
            general_runner()  # fail early if optional runtime is unavailable

    async def _call_llm(self, req: Request) -> AgentCallResult:
        if self._executor_name == 'langchain':
            return await general_runner()(self, req)
        return await super()._call_llm(req)

    def _build_system_prompt(self, req: Request) -> str:
        return f"{super()._build_system_prompt(req)}\n\n{POLICY_EVIDENCE_CONTRACT}\n{shared_fact_prompt(req)}"

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["triage_targets"] = ["technical", "billing", "escalation"]
        packet["response_mode"] = "answer_or_clarify"
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(general_tools())
        return tools


class TechnicalAgent(BaseAgent):
    agent_type    = AgentType.TECHNICAL
    profile = AgentProfile(
        role="技术故障诊断与排障",
        mission="基于错误码、环境和复现信息缩小根因范围，给出低风险、可验证的排查步骤。",
        workflow=("确认现象", "判断影响范围", "按网络/权限/配置/依赖排查", "给出验证方式", "判断升级条件"),
        input_contract=("错误码", "问题发生时间", "运行环境", "影响范围", "最近变更", "知识库上下文"),
        output_contract=("直接回应当前技术子问题", "只给必要且有据的步骤", "明确待验证假设", "只补充影响下一步的信息"),
        handoff_conditions=("生产大面积不可用", "数据丢失或权限异常", "需要后台日志、数据库或人工操作"),
        tool_scope=("search_knowledge_base", "lookup_error_code", "build_diagnostic_plan"),
        temperature=0.1,
        max_tokens=1200,
    )
    system_prompt = (
        "你是技术支持专家。专注于：故障排查、错误诊断、系统配置。"
        "提供清晰的步骤化解决方案。遇到需要后台操作的问题，说明需要升级处理。"
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._executor_name = role_executor_name(self.agent_type.value)
        if self._executor_name == 'langchain':
            role_runner()

    async def _call_llm(self, req: Request) -> AgentCallResult:
        if self._executor_name == 'langchain':
            return await role_runner()(self, req)
        return await super()._call_llm(req)

    def _build_system_prompt(self, req: Request) -> str:
        return f"{super()._build_system_prompt(req)}\n\n{POLICY_EVIDENCE_CONTRACT}\n{shared_fact_prompt(req)}"

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["diagnostic_fields"] = {
            "error_codes": req.entities.get("error_code", []),
            "environment_hint": "请从用户消息和背景中确认设备、系统、版本、网络",
            "risk_boundary": "不得要求密码、验证码、完整密钥；不得建议破坏性操作",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(technical_tools())
        return tools


class BillingAgent(BaseAgent):
    agent_type    = AgentType.BILLING
    profile = AgentProfile(
        role="账单核验与售后处理",
        mission="区分扣款、退款、发票、订阅等资金场景，解释可判断事实，并明确核验和人工审核边界。",
        workflow=("确认账单场景", "核对已提供、缺失与冲突字段", "区分订单/实付/退款金额", "按需解释有据政策与操作", "判断是否升级"),
        input_contract=("共享账单字段视图", "用户待核验陈述", "用户期望", "检索政策原文及工具能力边界"),
        output_contract=("仅当前任务需要的事实、补充与澄清", "有据子问题直接回答", "未覆盖子项单独说明", "仅按依据和当前任务给出必要操作或未知说明"),
        handoff_conditions=("实际退款或补偿", "重复扣款或支付成功但订单未生效", "发票作废/重开", "企业合同或大额订单"),
        tool_scope=("search_knowledge_base", "check_billing_fields", "compare_amounts"),
        temperature=0.0,
        max_tokens=1100,
    )
    system_prompt = (
        "你是账单服务专家。专注于：账单查询、退款申请、发票问题、订阅管理。"
        "对财务问题保持准确和专业。涉及实际退款操作时，说明需要人工审核。"
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._executor_name = role_executor_name(self.agent_type.value)
        if self._executor_name == 'langchain':
            role_runner()

    async def _call_llm(self, req: Request) -> AgentCallResult:
        if self._executor_name == 'langchain':
            return await role_runner()(self, req)
        return await super()._call_llm(req)

    def _build_system_prompt(self, req: Request) -> str:
        return f"{super()._build_system_prompt(req)}\n\n{POLICY_EVIDENCE_CONTRACT}\n{shared_fact_prompt(req)}"

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(billing_tools())
        return tools


class EscalationAgent(BaseAgent):
    """人工升级节点。

    升级不是一个普通问答 Prompt：它应该生成标准化的交接信息并停止普通
    Agent 继续编造答案。生产环境可在这里接工单系统、人工队列或 Webhook。
    """

    agent_type = AgentType.ESCALATION
    profile = AgentProfile(
        role="人工升级与交接",
        mission="确认升级原因，整理已知上下文，告知用户下一步，不执行未经授权的业务操作。",
        workflow=("确认升级原因", "整理已知信息", "标记优先级", "生成交接摘要"),
        input_contract=("用户消息", "意图", "紧急度", "结构化实体", "对话背景"),
        output_contract=("升级原因", "已知信息摘要", "还需补充的信息", "保守的后续说明"),
        handoff_conditions=("用户明确要求人工", "紧急或高风险场景"),
        tool_scope=("search_knowledge_base", "create_handoff_summary"),
        temperature=0.0,
        max_tokens=500,
    )
    system_prompt = "你负责客服人工升级交接，不要继续模拟已完成的后台操作。"

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(escalation_tools())
        return tools

    async def handle(self, req: Request) -> AgentResponse:
        t0 = time.monotonic()
        self.stats.total += 1
        intent = req.intent.value if req.intent else "unknown"
        urgency = req.urgency.name if req.urgency else "UNKNOWN"
        entities = json.dumps(req.entities or {}, ensure_ascii=False)
        content = (
            "我已将这个问题标记为人工升级处理。\n\n"
            f"升级原因：意图={intent}，紧急度={urgency}\n"
            f"已记录信息：{entities}\n"
            "请不要发送密码、短信验证码或完整支付凭证；人工客服会根据会话记录继续核验。"
        )
        ms = (time.monotonic() - t0) * 1000
        self.stats.success += 1
        self.stats.total_ms += ms
        return AgentResponse(
            agent_type=self.agent_type,
            content=content,
            success=True,
            latency_ms=ms,
            escalate=True,
            tools_used=[],
        )


TRUNCATION_NOTICE = "【回答未完成：生成达到输出上限；以下为已生成内容，不能视为完整处理结论。】"


def combine_candidates(responses):
    # Only remove our own generated metadata prefix, never rewrite candidate prose.
    return "\n\n".join(r.content.removeprefix(TRUNCATION_NOTICE).lstrip("\n")
                         if r.truncated else r.content for r in responses if r.content)


def display_completion(text: str, truncated: bool) -> str:
    return TRUNCATION_NOTICE + "\n" + text if truncated and not text.startswith(TRUNCATION_NOTICE) else text


class ComposedText(str):
    """Keeps compose()'s string interface, with request-local completion metadata."""
    def __new__(cls, text, response_complete=True, truncated=False, stop_reason=None, generation_details=None):
        obj = super().__new__(cls, display_completion(text, truncated))
        obj.response_complete = response_complete
        obj.truncated = truncated
        obj.stop_reason = stop_reason
        obj.generation_details = list(generation_details or [])
        return obj


class ResponseComposer:
    """多 Agent 汇总节点，统一主次、去重和输出边界。"""

    def __init__(self, client: AsyncAnthropic, model: str, skill_manager: Optional[Any] = None):
        self._client = client
        self._model = model
        self._skill_manager = skill_manager

    async def compose(self, req: Request, responses: List[AgentResponse]) -> str:
        # Compatibility callers may supply plain legacy candidates, but embedded
        # envelopes must not bypass the final display boundary or trigger repair.
        checked = []
        for response in responses:
            content, validation = render_reply(response.content, response.reply_materials)
            if not validation['protocol_valid'] or validation['protocol_used']:
                detail = {"stage":"candidate_boundary", "raw_response_text":response.content,
                          "output_validation":validation}
                response = replace(response, content=content,
                    success=response.success and validation['protocol_valid'],
                    response_complete=response.response_complete and validation['protocol_valid'],
                    generation_details=[*response.generation_details, detail])
            checked.append(response)
        responses = checked
        details = [d for response in responses for d in response.generation_details]
        incomplete = [response for response in responses if not response.response_complete or not response.success]
        if incomplete:
            # Partial candidates must not trigger an extra Composer model request.
            truncated = any(response.truncated for response in responses)
            return ComposedText(combine_candidates(responses),
                False, truncated, "max_tokens" if truncated else None, details)
        successful = [response for response in responses if response.success and response.content.strip()]
        if not successful:
            return ComposedText("抱歉，所有 Agent 均处理失败。", False)
        if len(successful) == 1:
            return ComposedText(successful[0].content, generation_details=details, stop_reason=successful[0].stop_reason)

        evidence = "\n\n".join(
            f"[{response.agent_type.value} Agent 输出]\n{response.content}"
            for response in successful
        )
        prompt = (
            "你是客服 Response Composer，负责把多个专业 Agent 的结果合并成一条最终回复。\n"
            "要求：以主 Agent 的结论为主，按用户问题优先级组织内容；去掉重复和冲突表述；"
            "不能补造订单、退款、后台查询结果；如果结论冲突，明确说明需要核验；"
            "保留必要的排查步骤、核验字段和升级边界。只输出下述协议的单一JSON对象，summary使用面向用户的中文，不提及 Agent。\n\n"
            f"主 Agent：{successful[0].agent_type.value}\n"
            f"用户问题：{req.message}\n"
            f"候选结果：\n{evidence}"
        )
        if self._skill_manager is not None:
            skill = self._skill_manager.prompt_for(req.message, "general")
            if skill:
                prompt += f"\n\n[通用客服输出边界]\n{skill}"
        prompt += "\n\n[结构化判断依据]\n" + json.dumps({
            "request_basis": response_inputs(req)["assessment_basis"],
            "candidate_basis": [{"agent":r.agent_type.value,"basis":r.assessment_basis} for r in successful],
            "semantics":"日期只用refund_window允许的购买来源；业务条件只用order_anomaly业务证据，候选自然语言不证明条件。"
        }, ensure_ascii=False)
        reply_materials = merge_materials(materials(response_inputs(req)),[r.reply_materials for r in successful])
        prompt += "\n\n" + OUTPUT_CONTRACT + "\n[reply_materials]\n" + json.dumps(reply_materials,ensure_ascii=False)
        prompt += f"\n\n{POLICY_EVIDENCE_CONTRACT}\n{COMPOSER_EVIDENCE_CONTRACT}"
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=_env_int("ECHOMIND_COMPOSER_MAX_TOKENS", 2048),
                extra_body={"thinking": {"type": "disabled"}},
                temperature=_env_float("ECHOMIND_COMPOSER_TEMPERATURE", 0.1),
                messages=[{"role": "user", "content": prompt}],
            )
            reason = getattr(response, "stop_reason", None)
            details.append({"stage": "composer", "stop_reason": reason,
                            "max_tokens": _env_int("ECHOMIND_COMPOSER_MAX_TOKENS", 2048)})
            content, validation = render_reply(extract_text_content(response.content).strip(),reply_materials,
                                               truncated=reason=='max_tokens', protocol_required=True)
            details[-1]['output_validation'] = validation
            details[-1]['raw_response_text'] = extract_text_content(response.content)
            if reason == "max_tokens":
                return ComposedText(content, False, True, reason, details)
            if content:
                return ComposedText(content, response_complete=validation["protocol_valid"], generation_details=details, stop_reason=reason)
        except Exception as ex:
            logger.warning("Response Composer 失败，使用确定性合并: %s", ex)

        # 汇总节点不可用时保留主次标签，避免丢失某个专业 Agent 的结论。
        return ComposedText("\n\n".join(
            f"{response.content}" if index == 0 else f"补充说明：\n{response.content}"
            for index, response in enumerate(successful)
        ), generation_details=details)


# ── 编排器 ────────────────────────────────────────────────────────────────────

class AgentOrchestrator:
    """
    多 Agent 编排器。

    路由逻辑（三层）：
      1. 意图 → Agent 类型映射
      2. 同类多实例时按 routing_score() 选最优
      3. 专属 Agent 失败时降级到 GeneralAgent
    """

    # Shared evidence vocabulary; intent prediction remains the recognizer's job.
    _TECHNICAL_KEYWORDS = (
        "崩溃", "报错", "error", "crash", "无法登录", "登录失败", "500", "401",
        "登录不了", "不能登录", "登不上", "登不进去", "闪退", "认证失败",
    )
    _BILLING_KEYWORDS = (
        "退款", "退货", "扣款", "发票", "账单", "支付", "订阅", "refund", "invoice", "多扣",
        "退费", "退钱", "重复收费", "重复收款", "重复收钱", "开票",
    )
    _GENERAL_KEYWORDS = ("订单", "物流", "快递", "配送", "会员", "积分", "咨询", "帮助")

    # 意图 → Agent 类型的静态映射（路由表）
    _INTENT_ROUTING: Dict[IntentCategory, AgentType] = {
        IntentCategory.TECHNICAL:  AgentType.TECHNICAL,
        IntentCategory.TECHNICAL_LOGIN: AgentType.TECHNICAL,
        IntentCategory.TECHNICAL_CRASH: AgentType.TECHNICAL,
        IntentCategory.BILLING:    AgentType.BILLING,
        IntentCategory.REFUND:     AgentType.BILLING,
        IntentCategory.INVOICE:    AgentType.BILLING,
        IntentCategory.PAYMENT_ISSUE: AgentType.BILLING,
        IntentCategory.ACCOUNT:    AgentType.BILLING,
        IntentCategory.ACCOUNT_SECURITY: AgentType.BILLING,
        IntentCategory.ESCALATION: AgentType.ESCALATION,
        IntentCategory.HUMAN_HANDOFF: AgentType.ESCALATION,
        # 其余意图 → GENERAL（默认）
    }

    # Monitor 的降权达到该值时，专业 Agent 暂停接收新请求并回退到 GeneralAgent。
    # 使用环境变量可按线上数据调整，默认值与 Monitor 的严重成功率惩罚上限一致。
    MONITOR_FALLBACK_PENALTY = 0.5

    def __init__(
        self,
        api_key:  str,
        base_url: Optional[str] = None,
        model:    str = "claude-3-5-sonnet-20241022",
        skill_manager: Optional[Any] = None,
        rag_tool_manager: Optional[Any] = None,
    ):
        from core.orchestration_backend import backend_name, graph_runner
        self._orchestration_backend = backend_name()
        self._graph_runner = graph_runner() if self._orchestration_backend == "langgraph" else None
        from evaluation.routing_policy.journal import journal_from_environment
        self._routing_journal = journal_from_environment()
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = AsyncAnthropic(**kwargs)

        self._intent_recognizer = IntentRecognizer(api_key=api_key, base_url=base_url, model=model)
        self._skill_manager = skill_manager
        self._composer = ResponseComposer(client, model, skill_manager)
        self._shared_tools: Dict[str, AgentToolSpec] = {}
        self._recent_tool_traces = deque(maxlen=_env_int("ECHOMIND_TOOL_TRACE_MAX", 200))

        # Agent 池：每种类型可有多个实例（水平扩展）
        self._pool: Dict[AgentType, List[BaseAgent]] = {
            AgentType.GENERAL: [self._make_agent(GeneralAgent, client, model, skill_manager)],
            AgentType.TECHNICAL: [self._make_agent(TechnicalAgent, client, model, skill_manager)],
            AgentType.BILLING: [self._make_agent(BillingAgent, client, model, skill_manager)],
            AgentType.ESCALATION: [self._make_agent(EscalationAgent, client, model, skill_manager)],
        }
        self.set_shared_tools(build_shared_rag_tools(rag_tool_manager))

    @staticmethod
    def _make_agent(
        agent_cls: type[BaseAgent],
        client: AsyncAnthropic,
        default_model: str,
        skill_manager: Optional[Any],
    ) -> BaseAgent:
        """按角色创建 Agent，并允许用环境变量覆盖该角色的模型。

        可使用更强模型，通用接待可使用更快模型，升级节点本身不需要调用 LLM。
        """
        profile = agent_cls.profile
        env_name = f"ECHOMIND_{agent_cls.agent_type.value.upper()}_MODEL"
        model = os.getenv(env_name, "").strip() or profile.model
        configured_profile = replace(profile, model=model) if model else profile
        return agent_cls(client, default_model, skill_manager, profile=configured_profile)

    def set_skill_manager(self, skill_manager: Optional[Any]) -> None:
        """更新 SkillManager 引用，供运行时重载或测试替换使用。"""
        self._skill_manager = skill_manager
        self._composer._skill_manager = skill_manager
        for agents in self._pool.values():
            for agent in agents:
                agent._skill_manager = skill_manager

    def set_shared_tools(self, tools: Optional[Dict[str, AgentToolSpec]]) -> None:
        """更新所有 Agent 共享的工具白名单。"""
        self._shared_tools = dict(tools or {})
        for agents in self._pool.values():
            for agent in agents:
                agent.set_shared_tools(self._shared_tools)

    async def recognize_intent(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ):
        """对外暴露意图识别，供 API 层先判断是否需要 RAG 等前置能力。"""
        return await self._intent_recognizer.recognize(message, history=history)

    def _record_tool_trace(self, result: OrchestratorResult) -> None:
        # Last boundary also covers deterministic merges and older/custom callers.
        safe, validation = render_reply(result.response, {})
        if not validation['protocol_valid'] or validation['protocol_used']:
            result.generation_details = [*result.generation_details, {
                "stage":"final_boundary", "raw_response_text":result.response,
                "output_validation":validation}]
            result.response = display_completion(safe, result.truncated)
            result.response_complete = result.response_complete and validation['protocol_valid']
        result.protocol_status = protocol_status(result.generation_details)
        trace = {
            "request_id": result.request_id,
            "timestamp": datetime.now().isoformat(),
            "intent": result.intent.value if result.intent else None,
            "primary_agent": result.primary_agent.value if result.primary_agent else None,
            "supporting_agents": [agent.value for agent in result.supporting_agents],
            "tools_used": list(result.tools_used),
            "tool_calls": list(result.tool_traces),
            "response_complete": result.response_complete,
            "truncated": result.truncated,
            "stop_reason": result.stop_reason,
            "generation_details": result.generation_details,
            "protocol_status": result.protocol_status,
            "escalated": result.escalated,
            "latency_ms": round(result.latency_ms, 1),
        }
        self._recent_tool_traces.append(trace)

    def get_tool_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        for trace in reversed(self._recent_tool_traces):
            if trace.get("request_id") == request_id:
                return trace
        return None

    def get_recent_tool_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        if not self._recent_tool_traces:
            return []
        limit = max(1, min(int(limit or 20), len(self._recent_tool_traces)))
        return list(reversed(list(self._recent_tool_traces)[-limit:]))

    # ── 主入口 ────────────────────────────────────────────────────────────────

    async def run(self, req: Request) -> OrchestratorResult:
        from evaluation.routing_policy.journal import observe_call
        return await observe_call(self, req, lambda: self._graph_runner(self, req)
                                  if self._graph_runner is not None else self._run_native(req))

    async def _run_native(self, req: Request) -> OrchestratorResult:
        """
        处理一次请求的完整流程：
          意图识别 → 路由选 Agent → 执行 → 检查升级 → 返回结果
        """
        t0 = time.monotonic()

        # 1. 意图识别（如果调用方已识别则跳过）
        if req.intent is None:
            intent_result = await self._intent_recognizer.recognize(req.message, history=req.history)
            req.intent  = intent_result.intent
            req.intent_group = intent_result.intent_group
            req.urgency = intent_result.urgency
            req.intent_confidence = intent_result.confidence

        if self._needs_clarification(req):
            from evaluation.routing_policy.journal import observe_clarification
            observe_clarification(self, req)
            result = OrchestratorResult(
                request_id=req.request_id,
                response="我还不能确定您要处理的是哪类问题。请补充一下是订单物流、退款账单、账户资料，还是技术故障？",
                agent_type=AgentType.GENERAL,
                intent=req.intent,
                escalated=False,
                latency_ms=(time.monotonic() - t0) * 1000,
                agent_types=[AgentType.GENERAL],
                primary_agent=AgentType.GENERAL,
                routing_reason="低置信度 OTHER 意图，先澄清用户需求",
                routing_confidence=req.intent_confidence,
            )
            self._record_tool_trace(result)
            return result

        # 复杂问题自动并行协作，例如同一句同时涉及登录故障和扣款/退款。
        decision = self._route_decision(req)
        from evaluation.routing_policy.journal import observe_selection
        observe_selection(self, req, decision)
        if decision.multi_agent:
            return await self.run_parallel(req, decision)

        # 2. 执行主 Agent（含降级）
        response = await self._execute(req, decision.primary_agent)

        return self._single_result(req, decision, response, t0)

    def _single_result(self, req, decision, response, t0):
        # 4. 升级检查
        escalated = False
        if response.escalate or req.urgency == UrgencyLevel.CRITICAL or req.intent in (
            IntentCategory.ESCALATION,
            IntentCategory.HUMAN_HANDOFF,
        ):
            escalated = True
            logger.warning(f"请求 {req.request_id} 触发升级: urgency={req.urgency}")
            # 生产环境：此处创建工单、通知人工客服

        result = OrchestratorResult(
            request_id=req.request_id,
            response=finalize_answer(response.content, req, response.response_complete),
            response_complete=response.response_complete,
            truncated=response.truncated,
            stop_reason=response.stop_reason,
            generation_details=response.generation_details,
            agent_type=response.agent_type,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
            agent_types=[response.agent_type],
            primary_agent=decision.primary_agent,
            supporting_agents=[],
            tools_used=list(response.tools_used),
            tool_traces=list(response.tool_traces),
            routing_reason=decision.reason,
            routing_confidence=decision.confidence,
        )
        self._record_tool_trace(result)
        return result

    async def run_parallel(self, req: Request, decision: RoutingDecision) -> OrchestratorResult:
        from evaluation.routing_policy.journal import observe_call
        return await observe_call(self, req, lambda: self._graph_runner(self, req, decision)
                                  if self._graph_runner is not None else self._run_parallel_native(req, decision))

    async def _run_parallel_native(self, req: Request, decision: RoutingDecision) -> OrchestratorResult:
        """
        并行派发给多个 Agent，合并结果。
        适用于复杂问题（如同时涉及技术和账单）。
        """
        t0 = time.monotonic()
        agent_types = decision.agent_types
        from evaluation.routing_policy.journal import observe_selection
        observe_selection(self, req, decision, caller_provided=True)
        tasks = [self._execute(req, at) for at in agent_types]
        responses = await asyncio.gather(*tasks, return_exceptions=True)

        return await self._parallel_result(req, decision, responses, t0)

    async def _parallel_result(self, req, decision, responses, t0):
        agent_types = decision.agent_types
        valid_responses = [r for r in responses if isinstance(r, AgentResponse)]
        if len(valid_responses) != len(responses):
            combined = ComposedText("\n\n".join(r.content for r in valid_responses), False,
                any(r.truncated for r in valid_responses),
                "max_tokens" if any(r.truncated for r in valid_responses) else None,
                [d for r in valid_responses for d in r.generation_details])
        else:
            combined = await self._composer.compose(req, valid_responses)
        escalated = any(isinstance(r, AgentResponse) and r.escalate for r in responses)
        tools_used = list(dict.fromkeys(
            tool_name
            for response in valid_responses
            for tool_name in response.tools_used
        ))
        tool_traces = [
            trace
            for response in valid_responses
            for trace in response.tool_traces
        ]
        result = OrchestratorResult(
            request_id=req.request_id,
            response=finalize_answer(str(combined), req, getattr(combined,"response_complete",False)),
            response_complete=getattr(combined, "response_complete", all(r.response_complete and r.success for r in valid_responses) and len(valid_responses)==len(responses)),
            truncated=getattr(combined, "truncated", any(r.truncated for r in valid_responses)),
            stop_reason=getattr(combined, "stop_reason", None),
            generation_details=getattr(combined, "generation_details", []),
            agent_type=decision.primary_agent,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
            agent_types=[
                r.agent_type for r in responses
                if isinstance(r, AgentResponse) and r.success
            ] or agent_types,
            primary_agent=decision.primary_agent,
            supporting_agents=decision.supporting_agents,
            tools_used=tools_used,
            tool_traces=tool_traces,
            routing_reason=decision.reason,
            routing_confidence=decision.confidence,
        )
        self._record_tool_trace(result)
        return result

    # ── 路由逻辑 ──────────────────────────────────────────────────────────────

    def _route(self, intent: Optional[IntentCategory], urgency: Optional[UrgencyLevel]) -> AgentType:
        """
        三层路由决策：
          1. 意图映射
          2. 紧急度覆盖（CRITICAL 直接升级）
          3. 默认 GENERAL
        """
        if urgency == UrgencyLevel.CRITICAL:
            return AgentType.ESCALATION

        if intent and intent in self._INTENT_ROUTING:
            target = self._INTENT_ROUTING[intent]
            # 如果目标类型有可用实例则使用，否则降级
            if target in self._pool and self._pool[target]:
                return target

        return AgentType.GENERAL

    def _route_decision(self, req: Request) -> RoutingDecision:
        """
        结构化路由决策。

        先处理紧急/转人工，再用领域分数决定主 Agent 和辅助 Agent。
        这样可以表达“主处理 + 辅助诊断”，避免关键词命中后无主次地拼接。
        """
        if req.urgency == UrgencyLevel.CRITICAL:
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason="紧急度为 CRITICAL，触发升级路由",
                confidence=1.0,
            )

        if req.intent in (IntentCategory.ESCALATION, IntentCategory.HUMAN_HANDOFF):
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason=f"意图为 {req.intent.value if req.intent else 'unknown'}，触发升级路由",
                confidence=max(req.intent_confidence, 0.8),
            )

        scope = self._request_scope(req)
        scores = self._domain_scores(req, scope)
        degraded_agents = {
            agent_type
            for agent_type in (AgentType.TECHNICAL, AgentType.BILLING)
            if scores.get(agent_type, 0.0) > 0 and self._monitor_degraded(agent_type)
        }
        available_scores = {
            agent_type: score
            for agent_type, score in scores.items()
            if agent_type == AgentType.GENERAL
            or (self._pool.get(agent_type) and agent_type not in degraded_agents)
        }
        if not available_scores:
            return RoutingDecision(
                primary_agent=AgentType.GENERAL,
                reason="无可用专属 Agent，降级到 GeneralAgent",
                confidence=0.1,
            )

        ordered = sorted(available_scores.items(), key=lambda item: item[1], reverse=True)
        primary_agent, primary_score = ordered[0]

        collaboration_targets = self._collaboration_targets(req, scope)
        supporting_agents = [
            agent_type
            for agent_type in collaboration_targets
            if agent_type != primary_agent and agent_type in available_scores
        ]

        # Scores choose the primary; auxiliaries require a scoped current task.
        # A second score-only pass must not resurrect excluded background.

        reason = self._routing_reason(req, available_scores, primary_agent, supporting_agents)
        if degraded_agents:
            degraded_text = ", ".join(sorted(agent.value for agent in degraded_agents))
            reason += f", monitor_fallback=[{degraded_text}]"
        return RoutingDecision(
            primary_agent=primary_agent,
            supporting_agents=supporting_agents,
            reason=reason,
            confidence=round(min(primary_score, 1.0), 3),
        )

    @classmethod
    def _request_scope(cls, req: Request) -> RequestScope:
        return routing_scope(req.message, cls._TECHNICAL_KEYWORDS + cls._BILLING_KEYWORDS
                             + cls._GENERAL_KEYWORDS + ("验证码",))

    def _domain_scores(self, req: Request, scope: Optional[RequestScope] = None) -> Dict[AgentType, float]:
        """按意图、关键词和实体为各领域 Agent 打分。"""
        msg = (scope if scope is not None else self._request_scope(req)).active_text.lower()
        scores = {
            AgentType.GENERAL: 0.1,
            AgentType.TECHNICAL: 0.0,
            AgentType.BILLING: 0.0,
        }

        if req.intent in (
            IntentCategory.QUERY,
            IntentCategory.ORDER_STATUS,
            IntentCategory.LOGISTICS,
            IntentCategory.REQUEST,
            IntentCategory.COMPLAINT,
            IntentCategory.GREETING,
            IntentCategory.FEEDBACK,
            IntentCategory.OTHER,
        ):
            scores[AgentType.GENERAL] += 0.55

        if req.intent in (
            IntentCategory.TECHNICAL,
            IntentCategory.TECHNICAL_LOGIN,
            IntentCategory.TECHNICAL_CRASH,
        ):
            scores[AgentType.TECHNICAL] += 0.75

        if req.intent in (
            IntentCategory.BILLING,
            IntentCategory.ACCOUNT,
            IntentCategory.ACCOUNT_SECURITY,
            IntentCategory.REFUND,
            IntentCategory.INVOICE,
            IntentCategory.PAYMENT_ISSUE,
        ):
            scores[AgentType.BILLING] += 0.75

        technical_kws = self._TECHNICAL_KEYWORDS + ("验证码",)
        billing_kws = self._BILLING_KEYWORDS
        general_kws = self._GENERAL_KEYWORDS

        technical_hits = sum(1 for kw in technical_kws if kw in msg)
        billing_hits = sum(1 for kw in billing_kws if kw in msg)
        general_hits = sum(1 for kw in general_kws if kw in msg)

        scores[AgentType.TECHNICAL] += min(0.45, technical_hits * 0.18)
        scores[AgentType.BILLING] += min(0.45, billing_hits * 0.18)
        scores[AgentType.GENERAL] += min(0.35, general_hits * 0.12)

        entities = req.entities or {}
        # Entity extraction is message-wide. Only values still present in active
        # evidence may boost a domain; historical 401/amounts must not leak back.
        if any(str(v).lower() in msg for v in entities.get("error_code", [])):
            scores[AgentType.TECHNICAL] += 0.2
        if any(str(v).lower() in msg for v in entities.get("amount", [])):
            scores[AgentType.BILLING] += 0.15
        if any(str(v).lower() in msg for v in entities.get("order_id", [])):
            scores[AgentType.GENERAL] += 0.1

        return {agent_type: round(score, 3) for agent_type, score in scores.items()}

    @staticmethod
    def _routing_reason(
        req: Request,
        scores: Dict[AgentType, float],
        primary_agent: AgentType,
        supporting_agents: List[AgentType],
    ) -> str:
        score_text = ", ".join(
            f"{agent_type.value}={score:.2f}"
            for agent_type, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        )
        support_text = ", ".join(agent.value for agent in supporting_agents) or "none"
        intent = req.intent.value if req.intent else "unknown"
        return (
            f"intent={intent}, group={req.intent_group or 'unknown'}, "
            f"primary={primary_agent.value}, supporting={support_text}, scores=[{score_text}]"
        )

    def _collaboration_targets(self, req: Request, scope: Optional[RequestScope] = None) -> List[AgentType]:
        """
        判断是否需要多个 Agent 并行协作。

        意图识别通常只返回一个主意图；这里用领域关键词补充检测复合问题，
        例如"登录报错且被重复扣款"需要技术和账单 Agent 同时处理。
        """
        msg = (scope if scope is not None else self._request_scope(req)).active_text.lower()
        targets: List[AgentType] = []

        technical_kws = self._TECHNICAL_KEYWORDS
        billing_kws = self._BILLING_KEYWORDS

        if req.intent in (
            IntentCategory.TECHNICAL,
            IntentCategory.TECHNICAL_LOGIN,
            IntentCategory.TECHNICAL_CRASH,
        ) or any(kw in msg for kw in technical_kws):
            targets.append(AgentType.TECHNICAL)
        if req.intent in (
            IntentCategory.BILLING,
            IntentCategory.ACCOUNT,
            IntentCategory.ACCOUNT_SECURITY,
            IntentCategory.REFUND,
            IntentCategory.INVOICE,
            IntentCategory.PAYMENT_ISSUE,
        ) or any(kw in msg for kw in billing_kws):
            targets.append(AgentType.BILLING)

        # 保持顺序去重，并只返回当前有实例的 Agent 类型。
        deduped = list(dict.fromkeys(targets))
        return [agent_type for agent_type in deduped if self._pool.get(agent_type)]

    @staticmethod
    def _needs_clarification(req: Request) -> bool:
        """低置信度且无明确意图时，先追问，避免误路由。"""
        if req.intent != IntentCategory.OTHER:
            return False
        text = (req.message or "").strip()
        if len(text) <= 2:
            return False
        return req.intent_confidence < 0.5

    def _best_agent(self, agent_type: AgentType) -> Optional[BaseAgent]:
        """
        性能路由：从同类 Agent 中选 routing_score() 最高的。
        这是"基于在线表现动态调整路由"的核心。
        """
        agents = self._pool.get(agent_type, [])
        if not agents:
            return None
        return max(agents, key=lambda a: a.stats.routing_score())

    def _monitor_degraded(self, agent_type: AgentType) -> bool:
        """专业 Agent 降权过高时由路由层回退，确保单实例部署也能生效。"""
        if agent_type in (AgentType.GENERAL, AgentType.ESCALATION):
            return False
        agents = self._pool.get(agent_type, [])
        if not agents:
            return False
        threshold = _env_float(
            "ECHOMIND_MONITOR_FALLBACK_PENALTY",
            self.MONITOR_FALLBACK_PENALTY,
        )
        penalties = [
            float(getattr(getattr(agent, "stats", None), "monitor_penalty", 0.0) or 0.0)
            for agent in agents
        ]
        # 只要还有一个健康实例就继续使用该专业类型；全部高降权时才回退。
        return min(penalties) >= min(max(threshold, 0.0), 0.9)

    async def _execute(self, req: Request, agent_type: AgentType) -> AgentResponse:
        """执行 Agent，失败时降级到 GeneralAgent。"""
        agent = self._best_agent(agent_type)
        if agent is None:
            agent = self._best_agent(AgentType.GENERAL)
        if agent is None:
            return AgentResponse(
                agent_type=AgentType.GENERAL,
                content="服务暂时不可用，请稍后重试。",
                success=False, response_complete=False,
            )

        response = await agent.handle(req)

        # 专属 Agent 失败时降级到 GeneralAgent
        if (not response.success and not response.truncated
                and not any(d.get("output_validation", {}).get("protocol_valid") is False for d in response.generation_details)
                and agent_type not in (AgentType.GENERAL, AgentType.ESCALATION)):
            logger.warning(f"{agent_type.value} 失败，降级到 GeneralAgent")
            fallback = self._best_agent(AgentType.GENERAL)
            if fallback:
                response = await fallback.handle(req)

        return response

    # ── 统计（供 Monitor 读取）────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        result = {}
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                result[key] = {
                    "total":        agent.stats.total,
                    "success_rate": round(agent.stats.success_rate, 3),
                    "avg_ms":       round(agent.stats.avg_ms, 1),
                    "monitor_penalty": round(agent.stats.monitor_penalty, 3),
                    "routing_score": round(agent.stats.routing_score(), 3),
                    "role": agent.profile.role,
                    "workflow": list(agent.profile.workflow),
                    "tool_scope": list(agent.profile.tool_scope),
                    "available_tools": list(agent.get_tools()),
                    "model": agent._model,
                }
        return result

    def update_routing_penalties(self, penalties: Dict[str, float]) -> None:
        """
        接收 Monitor 的在线表现反馈，动态调整路由惩罚项。

        penalties 的 key 使用 get_stats() 中的 agent key，例如 technical_0。
        """
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                penalty = penalties.get(key, 0.0)
                agent.stats.monitor_penalty = min(max(penalty, 0.0), 0.9)

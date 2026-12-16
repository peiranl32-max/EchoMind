"""Simulated appointments with an optional DeepSeek guide-answer provider."""

import os
import re
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from anyio import from_thread
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError

from memory.working_memory import append_turn, read_turns, working_key
from monitor.hospital_monitor import HospitalMonitor
from workflows.hospital_booking import DAYPARTS, BookingConflict, BookingNotFound, BookingUnavailable, HospitalBooking
from workflows.hospital_language import hospital_lookup_text, interpret_hospital_chat
from workflows.hospital_navigation import get_guide, grounded_advice, route_intent
from workflows.shenzhen_guides import OFFICIAL_GUIDES


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchInput(Input):
    campus: str = Field(min_length=1, max_length=40)
    department: str = Field(min_length=1, max_length=40)
    date: date
    daypart: Literal["morning", "afternoon", "evening"] | None = None


class SlotInput(Input):
    slot_id: str = Field(min_length=1, max_length=100)


class CancelInput(Input):
    booking_id: str = Field(min_length=1, max_length=100)


class RescheduleInput(SlotInput):
    booking_id: str = Field(min_length=1, max_length=100)
    original_slot_id: str = Field(min_length=1, max_length=100)
    original_revision: int = Field(ge=0, strict=True)


class ChatInput(Input):
    message: str = Field(min_length=1, max_length=200)


class PreferencesInput(Input):
    campus: str | None = Field(default=None, min_length=1, max_length=40)
    department: str | None = Field(default=None, min_length=1, max_length=40)


def _changes(message: str, catalog: dict) -> dict:
    if re.search(r"不想|不要|不用|不去|别改|不是|除外|以外|改不|不要改", message):
        raise ValueError("请直接说明希望选择的院区、科室和日期。")
    patch = {}
    for field, plural in (("campus", "campuses"), ("department", "departments")):
        candidates = [
            item["id"] for item in catalog[plural]
            if item["name"] in message or re.search(
                r"(?<![a-zA-Z0-9_-])" + re.escape(item["id"]) + r"(?![a-zA-Z0-9_-])",
                message, re.IGNORECASE,
            )
        ]
        if len(candidates) > 1:
            raise ValueError("请只选择一个院区和一个科室。")
        if candidates:
            patch[field] = candidates[0]

    today = date.fromisoformat(catalog["today"])
    aliases = {"今天": 0, "明天": 1, "后天": 2}
    explicit = re.findall(
        r"(?<![\d年])(?:\d{4}-\d{2}-\d{2}(?!\d)|(?:\d{4}年)?\d{1,2}月\d{1,2}[日号])",
        message,
    )
    if not explicit and re.search(r"\d{4}[-年]|\d{1,2}月", message):
        raise ValueError("日期无效，请使用 YYYY-MM-DD 或选择日历日期。")
    relative = re.findall(r"今天|明天|后天|(?:下|本|这)?(?:周|星期)[一二三四五六日天]", message)
    if len(explicit) + len(relative) > 1:
        raise ValueError("请只选择一个就诊日期。")
    if explicit:
        value = explicit[0]
        try:
            if "月" in value:
                year, month, day = re.fullmatch(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})[日号]", value).groups()
                selected = date(int(year) if year else today.year, int(month), int(day))
                if year is None and selected < today:
                    selected = selected.replace(year=today.year + 1)
            else:
                selected = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("日期无效，请使用 YYYY-MM-DD 或选择日历日期。") from exc
        patch["date"] = selected.isoformat()
    elif relative:
        value = relative[0]
        if value in aliases:
            offset = aliases[value]
        else:
            weekday = "一二三四五六日".index(value[-1].replace("天", "日"))
            offset = weekday - today.weekday()
            if value.startswith("下") or (offset < 0 and not value.startswith(("本", "这"))):
                offset += 7
        patch["date"] = (today + timedelta(days=offset)).isoformat()
    return patch


def _public_schedule_enabled() -> bool:
    return os.getenv("ECHOMIND_HOSPITAL_PUBLIC_SCHEDULE_ENABLED", "").strip().lower() == "true"


def _memory_profile_key(request: Request):
    key = request.headers.get("X-EchoMind-Memory-Key")
    if key is not None and not re.fullmatch(r"(?:em_)?[0-9a-f]{64}", key, flags=re.ASCII):
        raise HTTPException(400, "记忆凭据格式无效。")
    return key


def create_app(booking: HospitalBooking | None = None, *, agents=None, working_redis=None, lifespan=None,
               long_memory=None, public_schedule=None, public_guides=None, skill_manager=None,
               runtime_status=None, alert_webhook=None, guide_by_id=get_guide, operations=None, model_config=None,
               handoffs=None, profile_background=None, rail_directory=None) -> FastAPI:
    service = booking if booking is not None else HospitalBooking()
    monitor = HospitalMonitor()
    rail = None
    if rail_directory:
        from api.rail_booking import RailBooking

        rail = RailBooking(service, rail_directory)

    @asynccontextmanager
    async def startup(app):
        async with AsyncExitStack() as resources:
            if lifespan is not None:
                await resources.enter_async_context(lifespan(app))
            if profile_background is not None:
                resources.push_async_callback(profile_background.aclose)
            if alert_webhook:
                await resources.enter_async_context(monitor.webhook(alert_webhook))
            yield

    app = FastAPI(title="EchoMind 门诊预约导航", version="0.1.0", lifespan=startup)
    if getattr(agents, "integrated", False):
        agents.model_available = monitor.model_available
        agents.role_model_allowed = monitor.role_model_allowed
        agents.route_role_scores = monitor.routing_scores

    def record_profile_usage(report, purpose):
        if not report.get("model_calls"):
            return
        model = {name: report[name] for name in ("model_calls", "usage", "stop_reason") if name in report}
        monitor.record([{"stage": "model", "agent": "memory", "purpose": purpose,
                         "status": "ok" if report["status"] == "generated" else report["status"], **model}],
                       0, chat_response=False)

    if profile_background is not None:
        profile_background.observe = partial(record_profile_usage, purpose="profile_background")
        profile_background.model_available = monitor.model_available
    if operations is not None:
        app.include_router(operations)
    public_enabled = _public_schedule_enabled()
    if public_enabled and public_schedule is None:
        from workflows.shenzhen_schedule import PublicSchedule

        public_schedule = PublicSchedule()

    async def fail(_request: Request, exc: Exception) -> JSONResponse:
        status = {BookingNotFound: 404, BookingConflict: 409, BookingUnavailable: 503}[type(exc)]
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    app.add_exception_handler(BookingNotFound, fail)
    app.add_exception_handler(BookingConflict, fail)
    app.add_exception_handler(BookingUnavailable, fail)

    @app.middleware("http")
    async def measure_workflow(request: Request, call_next):
        if not (request.url.path == "/sessions" or request.url.path.startswith("/sessions/")
                or request.url.path.startswith("/memory/")):
            return await call_next(request)
        started = monotonic()
        code = 500
        try:
            response = await call_next(request)
            code = response.status_code
            if "X-EchoMind-Memory-Key" in request.headers:
                response.headers["Cache-Control"] = "no-store"
            return response
        finally:
            route = request.scope.get("route")
            monitor.record_request(request.method, getattr(route, "path", "unmatched"), code,
                                   (monotonic() - started) * 1000)

    def result(state, intent, message=None, *, slots=None, alternative_slots=None, tools=(), question="",
               changed_fields=(), supporting_intents=(), plan_trace=None, admin_memory=None,
               requested_daypart=None, profile_key=None, handoff=None, harness=None):
        started = monotonic()
        if agents is None:
            advice = grounded_advice(question, intent)
            citations = {doc["id"]: doc for doc in advice["citations"]}
            parts = [advice["answer"] if message is None else message]
            for supporting in supporting_intents:
                extra = grounded_advice(question, supporting)
                if extra["answer"] not in parts:
                    parts.append(extra["answer"])
                citations.update({doc["id"]: doc for doc in extra["citations"]})
            response = {
                "agent": advice["agent"],
                "message": "\n\n".join(parts),
                "citations": list(citations.values()),
                "trace": [
                    {"stage": "route", "intent": intent, "agent": advice["agent"]},
                    {"stage": "retrieve", "source_ids": [doc["id"] for doc in advice["citations"]],
                     "backend": "local_keywords"},
                ],
            }
        else:
            response = from_thread.run(partial(
                agent_response, state, intent, question, message, changed_fields, tools,
                supporting_intents, admin_memory, profile_key,
                not (plan_trace and plan_trace.get("model_calls")),
            ))
        trace = [
            {"stage": "memory", "changed_fields": list(changed_fields),
             "backend": "redis" if working_redis is not None else "in_memory"},
            *([plan_trace] if plan_trace else []),
            *response["trace"],
            *([{"stage": "harness", **harness}] if harness else []),
            *({"stage": "tool", "name": tool} for tool in tools),
            *([{"stage": "handoff", "status": handoff["status"], "reason": handoff["reason"]}]
              if handoff else []),
        ]
        monitor.record(trace, (monotonic() - started) * 1000)
        protocol = next((item for item in trace if item["stage"] == "protocol"), {})
        route = next((item for item in trace if item["stage"] == "route"), {})
        model_stages = [item for item in trace if item["stage"] in ("model", "intent") and item.get("model_calls")]
        complete = protocol.get("response_complete", True)
        truncated = any(item.get("stop_reason") == "max_tokens" for item in (*model_stages, protocol))
        answer_model = next((item for item in reversed(model_stages) if item.get("purpose") == "answer"), {})
        request_id = route.get("request_id") or str(uuid4())
        monitor.remember_trace(state["session_id"], request_id, trace)
        generation = [
            item for item in trace if item["stage"] in {"model", "intent", "protocol", "composer"}
        ]
        return {
            **state,
            "slots": [] if slots is None else slots,
            "alternative_slots": [] if alternative_slots is None else alternative_slots,
            "requested_daypart": requested_daypart,
            **response,
            "request_id": request_id,
            "intent": intent,
            "routing_reason": route.get("routing_reason", "门诊预约规则路由"),
            "routing_confidence": route.get("routing_confidence", 1.0),
            "protocol_status": protocol.get("status", "legacy_plain"),
            "stop_reason": "max_tokens" if truncated else answer_model.get("stop_reason") or protocol.get("stop_reason"),
            "generation_details": generation,
            "response_complete": complete,
            "truncated": truncated,
            "fallback_used": any(item.get("status") != "ok" for item in model_stages)
            or any(item.get("status") == "monitor_fallback" for item in trace),
            "trace": trace,
            **({"harness": harness} if harness else {}),
            **({"handoff": handoff} if handoff else {}),
        }

    async def read_admin_memory(session_key, intent=None, action=None, query="", match_context=False, profile_key=None):
        empty = {"summaries": [], "preferences": {}}
        if long_memory is None:
            return "disabled", empty
        try:
            return "ok", await long_memory.read(session_key, intent=intent, action=action,
                                                query=query, match_context=match_context, profile_key=profile_key)
        except (RedisError, ValueError):
            return "unavailable", empty

    async def agent_response(state, intent, question, message, changed_fields, tools,
                             supporting_intents, admin_memory, profile_key, allow_retrieval_model):
        key = working_key("echomind-hospital-demo", state["session_id"])
        history = []
        memory_status = "ok"
        if working_redis is not None:
            try:
                history = await read_turns(working_redis, key, 8)
            except (RedisError, ValueError):
                memory_status = "unavailable"
        admin_status, admin = admin_memory or await read_admin_memory(
            state["session_id"], intent, query=question, profile_key=profile_key,
        )
        options = {"supporting_intents": supporting_intents} if supporting_intents else {}
        if getattr(agents, "integrated", False):
            options["allow_retrieval_model"] = allow_retrieval_model
        recent = [{"role": turn["role"], "content": turn["content"]} for turn in history]
        if getattr(agents, "accepts_administrative_memory", False):
            options["administrative_memory"] = admin
        elif admin["summaries"]:
            latest = admin["summaries"][0]
            fields = "；".join(f"{name}={value}" for name, value in latest["context"].items())
            recent.insert(0, {"role": "assistant", "content": f"历史预约摘要。{latest['intent']}。{fields}"})
        report = await agents.run(
            intent, question=question, context=state["context"], message=message,
            history=recent, **options,
        )
        if working_redis is not None:
            try:
                # Persist generated administrative state, never free-form patient text.
                context = state["context"]
                content = "；".join(f"{field}={value}" for field, value in context.items() if value)
                await append_turn(working_redis, key, {
                    "role": "assistant", "content": f"{intent}。{content}",
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "metadata": {"agent": report["agent"], "changed_fields": list(changed_fields),
                                 "tools": list(tools)},
                }, limit=12)
            except RedisError:
                memory_status = "unavailable"
        report["trace"].append({
            "stage": "working_memory", "backend": "redis" if working_redis is not None else "disabled",
            "status": memory_status, "prior_turns": len(history),
        })
        if long_memory is not None:
            try:
                recorded = False
                if tools:
                    recorded = await long_memory.record(state["session_id"], intent=intent, context=state["context"],
                                                        tools=tools, profile_key=profile_key)
                elif (message is None and question and hasattr(long_memory, "record_dialogue")
                      and report.get("citations") and all(doc.get("id") != "scope" for doc in report["citations"])
                      and any(item["stage"] == "protocol" and item.get("status") == "structured_valid"
                              and item.get("response_complete") is True for item in report["trace"])
                      and not any(item.get("stop_reason") == "max_tokens" for item in report["trace"])):
                    recorded = await long_memory.record_dialogue(state["session_id"], question=question, intent=intent,
                                                                 profile_key=profile_key)
                if recorded and profile_key and profile_background is not None:
                    profile_background.schedule(profile_key)
            except (RedisError, ValueError):
                admin_status = "unavailable"
        report["trace"].append({
            "stage": "history_memory", "status": admin_status,
            "summary_used": bool(admin["summaries"]), "preference_fields": sorted(admin["preferences"]),
            "recall": admin.get("recall", "recent"),
            "recall_backend": admin.get("recall_backend", "redis"),
        })
        return report

    @app.get("/health")
    def health():
        status = {"simulation": True, "mode": "integrated" if agents is not None else "offline"}
        if rail is not None:
            status["harness"] = "echorail"
        if getattr(agents, "chat_provider", None) == "deepseek":
            status["chat_provider"] = "deepseek"
            status.update(model_config or {})
        if runtime_status is not None:
            status["stack"] = dict(runtime_status)
        return status

    @app.get("/monitor")
    def monitoring():
        return monitor.snapshot()

    @app.get("/metrics")
    def metrics():
        payload, media_type = monitor.prometheus()
        return Response(payload, headers={"Content-Type": media_type})

    if skill_manager is not None:
        @app.get("/skills")
        def hospital_skills():
            return {"loaded": [item.name for item in skill_manager.skills], "error_count": len(skill_manager.errors)}

        @app.post("/skills/reload")
        def reload_hospital_skills():
            skill_manager.reload()
            return hospital_skills()

    @app.get("/", include_in_schema=False)
    def dashboard():
        page = Path(__file__).with_name("hospital_dashboard.html")
        if not public_enabled:
            return FileResponse(page, media_type="text/html")
        return HTMLResponse(page.read_text(encoding="utf-8").replace(
            "<!-- PUBLIC_SCHEDULE_LINK -->",
            '<a href="/public-schedule">深圳市中医院公开排班</a>',
        ))

    public_routes = APIRouter(prefix="/public-schedule")

    @public_routes.get("", include_in_schema=False)
    def public_schedule_page():
        return FileResponse(Path(__file__).with_name("hospital_public_schedule.html"), media_type="text/html")

    @public_routes.get("/data")
    def public_schedule_data(
        department: str = Query("", max_length=32),
        doctor: str = Query("", max_length=24),
        day: date | None = Query(None, alias="date"),
    ):
        department, doctor = department.strip(), doctor.strip()
        if not (department or doctor):
            raise HTTPException(422, "请输入科室或医师关键词。")
        if any(value and not re.fullmatch(r"[\w·・（）() -]+", value) for value in (department, doctor)):
            raise HTTPException(422, "请输入有效的科室或医师关键词。")
        try:
            return public_schedule.search(department=department, doctor=doctor, day=day)
        except ValueError as exc:
            raise HTTPException(422, "请选择院方公开查询范围内的日期。") from exc

    @public_routes.get("/guides")
    def public_schedule_guide(topic: str = "booking"):
        if topic not in OFFICIAL_GUIDES:
            raise HTTPException(404, "没有对应的公开指南。")
        guide, backend = (public_guides.card(topic) if public_guides is not None
                          else (OFFICIAL_GUIDES[topic], "official_source_card"))
        return {"citations": [guide], "retrieval_backend": backend}

    @app.get("/catalog")
    def catalog():
        return service.catalog()

    if public_enabled:
        app.include_router(public_routes)

    @app.get("/guides/{guide_id}")
    def guide(guide_id: str):
        doc = guide_by_id(guide_id)
        if doc is None:
            raise HTTPException(404, "指南不存在。")
        return doc

    @app.post("/sessions", status_code=201)
    def create_session():
        return service.new_session()

    @app.get("/sessions/{session_id}")
    def session(session_id: UUID):
        return service.state(str(session_id))

    @app.get("/sessions/{session_id}/trace/tools")
    def session_traces(session_id: UUID, limit: int = Query(20, ge=1, le=50)):
        session_key = str(session_id)
        service.state(session_key)
        return JSONResponse({"items": monitor.recent_traces(session_key, limit=limit)},
                            headers={"Cache-Control": "no-store"})

    @app.get("/sessions/{session_id}/trace/tool/{request_id}")
    def session_trace(session_id: UUID, request_id: UUID):
        session_key = str(session_id)
        service.state(session_key)
        trace = monitor.recent_traces(session_key, request_id=str(request_id))
        if trace is None:
            raise HTTPException(404, "此会话没有对应的执行记录。")
        return JSONResponse(trace, headers={"Cache-Control": "no-store"})

    @app.get("/sessions/{session_id}/memory")
    def session_memory(session_id: UUID, http_request: Request):
        session_key = str(session_id)
        profile_key = _memory_profile_key(http_request)
        service.state(session_key)
        status, data = from_thread.run(partial(read_admin_memory, session_key, profile_key=profile_key))
        if status == "unavailable":
            raise HTTPException(503, "预约记忆暂不可用。")
        return {**data, "status": status}

    @app.put("/sessions/{session_id}/preferences")
    def set_preferences(session_id: UUID, request: PreferencesInput, http_request: Request):
        session_key = str(session_id)
        _memory_profile_key(http_request)
        service.state(session_key)
        if long_memory is None:
            raise HTTPException(503, "当前模式无法保存常用条件。")
        try:
            from_thread.run(long_memory.set_preferences, session_key, request.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(422, "请选择有效的模拟院区和科室。") from exc
        except RedisError as exc:
            raise HTTPException(503, "预约记忆暂不可用。") from exc
        return session_memory(session_id, http_request)

    @app.delete("/sessions/{session_id}/memory", status_code=204)
    def clear_memory(session_id: UUID):
        session_key = str(session_id)
        service.set_time_clarification(session_key, False)
        recent_key = (
            working_key("echomind-hospital-demo", session_key) if working_redis is not None else None
        )
        try:
            if long_memory is not None:
                from_thread.run(long_memory.clear, session_key, recent_key)
            elif recent_key is not None:
                from_thread.run(working_redis.delete, recent_key)
        except RedisError as exc:
            raise HTTPException(503, "预约记忆暂不可用。") from exc
        return Response(status_code=204)

    @app.delete("/memory/profile", status_code=204)
    async def clear_memory_profile(request: Request):
        profile_key = _memory_profile_key(request)
        if profile_key is None:
            raise HTTPException(400, "缺少此浏览器的记忆凭据。")
        if long_memory is None:
            raise HTTPException(503, "当前模式无法清除跨会话记忆。")
        try:
            await long_memory.clear_profile(profile_key)
        except RedisError as exc:
            raise HTTPException(503, "预约记忆暂不可用。") from exc
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.post("/memory/profile", status_code=204)
    async def enable_memory_profile(request: Request):
        profile_key = _memory_profile_key(request)
        if profile_key is None or profile_key.startswith("em_"):
            raise HTTPException(400, "请使用有效的浏览器记忆凭据。")
        if long_memory is None:
            raise HTTPException(503, "当前模式无法启用跨会话记忆。")
        try:
            await long_memory.enable_profile(profile_key)
        except RedisError as exc:
            raise HTTPException(503, "预约记忆暂不可用。") from exc
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.post("/memory/accounts", status_code=201)
    async def create_memory_account():
        if long_memory is None:
            raise HTTPException(503, "当前模式无法创建演示记忆账号。")
        try:
            key = await long_memory.create_account()
        except (RedisError, RuntimeError) as exc:
            raise HTTPException(503, "暂时无法创建演示记忆账号。") from exc
        return JSONResponse({"key": key}, status_code=201, headers={"Cache-Control": "no-store"})

    @app.post("/memory/profile/refresh")
    async def refresh_memory_profile(request: Request):
        key = _memory_profile_key(request)
        if key is None:
            raise HTTPException(400, "请先开启跨会话记忆。")
        if long_memory is None:
            raise HTTPException(503, "跨会话记忆暂不可用。")
        try:
            report = await long_memory.refresh_profile(key)
        except (RedisError, ValueError):
            raise HTTPException(503, "跨会话记忆暂不可用。") from None
        record_profile_usage(report, "profile")
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    @app.get("/memory/accounts/current", status_code=204)
    async def verify_memory_account(request: Request):
        key = _memory_profile_key(request)
        if key is None or not key.startswith("em_"):
            raise HTTPException(400, "请提供演示记忆账号的访问码。")
        if long_memory is None:
            raise HTTPException(503, "当前模式无法读取演示记忆账号。")
        try:
            active = await long_memory.account_active(key)
        except RedisError as exc:
            raise HTTPException(503, "预约记忆暂不可用。") from exc
        if not active:
            raise HTTPException(404, "演示记忆账号不存在或已清除。")
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.post("/sessions/{session_id}/search")
    def search(session_id: UUID, request: SearchInput, http_request: Request):
        session_key = str(session_id)
        context = request.model_dump(mode="json", exclude={"daypart"})
        return availability(session_key, context, daypart=request.daypart, profile_key=_memory_profile_key(http_request))

    def availability(session_key: str, patch: dict, question: str = "", *, daypart=None, **chat_details):
        try:
            previous = service.state(session_key)["context"]
            if "date" not in patch and previous["date"] and previous["date"] < service.catalog()["today"]:
                return result(service.state(session_key), "availability", "已保存的日期已过，请先选择新的就诊日期。",
                              question=question, **chat_details)
            state = service.update_context(session_key, **patch)
            context = state["context"]
            changed_fields = [field for field in patch if previous.get(field) != context.get(field)]
            if not all(context.get(field) for field in ("campus", "department", "date")):
                return result(state, "availability", "请补齐院区、科室和日期。已选择的条件会保留。",
                              tools=("update_context",), question=question, changed_fields=changed_fields,
                              **chat_details)
            slots, alternative_slots = service.availability(**context, daypart=daypart)
        except (BookingConflict, BookingNotFound):
            raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        available = sum(slot["remaining"] > 0 for slot in slots)
        period = DAYPARTS[daypart][0] if daypart else ""
        tools = ("update_context", "search_slots")
        if available:
            message = f"找到 {available} 个{period}可选时段。"
        else:
            tools += ("search_alternative_slots",)
            if daypart:
                message = (f"当前院区{period}没有可选时段，可查看其他院区同科室的{period}时段。"
                           if alternative_slots else f"该日期{period}没有可选时段，请更换时段、日期或院区。")
            else:
                message = ("当前院区已满，可查看其他院区同科室的可选时段。" if alternative_slots
                           else "该日期没有可选时段，请更换日期或院区。")
        return result(state, "availability", message, slots=slots, alternative_slots=alternative_slots,
                      tools=tools, question=question, changed_fields=changed_fields,
                      requested_daypart=daypart, **chat_details)

    @app.post("/sessions/{session_id}/select")
    def select(session_id: UUID, request: SlotInput):
        state = service.select(str(session_id), request.slot_id)
        appointment = state["appointment"]
        if appointment and appointment["status"] == "confirmed":
            return result(state, "reschedule", "已选新时段。原预约仍有效，请核对后确认改期。",
                          tools=("select_slot",))
        return result(state, "booking", "已选定时段。请核对日期和时段，再确认模拟预约。",
                      tools=("select_slot",))

    @app.post("/sessions/{session_id}/confirm")
    def confirm(session_id: UUID, request: SlotInput, http_request: Request):
        profile_key = _memory_profile_key(http_request)
        state = service.confirm(str(session_id), request.slot_id)
        return result(state, "booking", "模拟预约已确认，可查看确认单。",
                      tools=("confirm_booking",), profile_key=profile_key)

    @app.post("/sessions/{session_id}/reschedule")
    def reschedule(session_id: UUID, request: RescheduleInput, http_request: Request):
        profile_key = _memory_profile_key(http_request)
        harness = None
        if rail is not None:
            state, harness = rail.reschedule({"session_id": str(session_id), **request.model_dump()})
        else:
            state = service.reschedule(
                str(session_id), request.booking_id, request.slot_id, request.original_slot_id,
                original_revision=request.original_revision,
            )
        return result(state, "reschedule", "模拟预约已改期，新时段已确认，原时段已释放。",
                      tools=() if harness and harness["replayed"] else ("reschedule_booking",),
                      profile_key=profile_key, harness=harness)

    @app.post("/sessions/{session_id}/cancel")
    def cancel(session_id: UUID, request: CancelInput, http_request: Request):
        profile_key = _memory_profile_key(http_request)
        state = service.cancel(str(session_id), request.booking_id)
        return result(state, "cancel", "模拟预约已取消，号源已释放。",
                      tools=("cancel_booking",), profile_key=profile_key)

    @app.post("/sessions/{session_id}/chat")
    def chat(session_id: UUID, request: ChatInput, http_request: Request):
        session_key = str(session_id)
        profile_key = _memory_profile_key(http_request)
        state = service.state(session_key)
        intent = route_intent(request.message)
        catalog = service.catalog()
        rule_patch, rule_error = {}, None
        try:
            rule_patch = _changes(hospital_lookup_text(request.message), catalog)
        except ValueError as exc:
            rule_error = str(exc)
        if handoffs is not None:
            task_reply = from_thread.run(handoffs.chat_turn, session_key, request.message, state, rule_patch, rule_error)
            if task_reply is not None:
                task, reply = task_reply
                return result(state, "navigation", reply, profile_key=profile_key, handoff=task,
                              plan_trace={"stage": "intent", "intent": "navigation", "status": "handoff",
                                          "model_calls": 0})
        admin_memory = None
        if agents is not None and hasattr(agents, "interpret"):
            from memory.hospital_memory import historical_search_query

            if historical_search_query(request.message):
                admin_memory = from_thread.run(read_admin_memory, session_key, "availability", "search_slots",
                                               request.message, True, profile_key)
                history_status, admin = admin_memory
                summaries = admin["summaries"]
                if history_status == "unavailable":
                    reply = "暂时读不到历史查号摘要。"
                elif not summaries:
                    reply = "还没有可回查的查号摘要。" if profile_key else "这个会话里还没有可回查的查号摘要。"
                else:
                    last = summaries[0]["context"]
                    campus_labels = {entry["id"]: entry["name"] for entry in catalog["campuses"]}
                    department_labels = {entry["id"]: entry["name"] for entry in catalog["departments"]}
                    details = (campus_labels.get(last.get("campus")), department_labels.get(last.get("department")),
                               last.get("date"))
                    reply = "上次查号的条件是 " + "、".join(part for part in details if part) + "。"
                return result(state, "availability", reply, admin_memory=admin_memory, profile_key=profile_key,
                              plan_trace={"stage": "intent", "intent": "availability", "status": "history_lookup",
                                          "model_calls": 0})
            admin_memory = from_thread.run(read_admin_memory, session_key, intent, None, request.message, False, profile_key)
            _, admin = admin_memory
            plan = from_thread.run(partial(
                agents.interpret, request.message, state["context"], catalog=catalog, history=admin,
                rule_patch=rule_patch, rule_error=rule_error, pending_time=state["time_clarification_pending"],
            ))
        else:
            admin = {"preferences": {}}
            plan = interpret_hospital_chat(
                request.message, state["context"], catalog=catalog, rule_patch=rule_patch, rule_error=rule_error,
                pending_time=state["time_clarification_pending"],
            )
            if rule_error and plan.intent == "availability" and plan.clarification:
                raise HTTPException(422, rule_error)
        details = {"plan_trace": plan.trace, "admin_memory": admin_memory, "profile_key": profile_key,
                   "supporting_intents": plan.supporting_intents}
        if plan.clarification:
            if plan.pending_time or state["time_clarification_pending"]:
                state = service.set_time_clarification(
                    session_key, plan.pending_time, expected_context=state["context"],
                )
            return result(state, plan.intent, plan.clarification, question=request.message, **details)
        if plan.lookup:
            patch = dict(plan.patch)
            if re.match(r"^(?:请)?(?:按|用|使用)(?:我)?常用", request.message):
                patch = {**admin["preferences"], **patch}
            return availability(session_key, patch, request.message, daypart=plan.daypart, **details)
        if state["time_clarification_pending"]:
            state = service.set_time_clarification(session_key, False, expected_context=state["context"])
        response_intent = plan.intent if agents is not None or plan.supporting_intents else intent
        return result(state, response_intent, question=request.message, **details)

    return app


def create_integrated_app() -> FastAPI:
    """Build the demo around its dedicated Redis and Chroma services."""
    from redis import Redis
    from redis.asyncio import Redis as AsyncRedis

    from api.hospital_operations import HospitalHandoffs, create_operations_router, read_operations_token
    from core.skill_loader import SkillManager
    from evaluation.routing_policy.hospital import open_hospital_journal
    from memory.hospital_memory import HospitalHistoryIndex, HospitalMemory, memory_profile_generator
    from memory.hospital_profile_background import HospitalProfileBackground
    from workflows.hospital_agents import HospitalAgents
    from workflows.hospital_navigation import HospitalGuideSearch, hospital_guide_backend

    provider = os.getenv("ECHOMIND_HOSPITAL_PROVIDER", "local").strip().lower()
    if provider not in {"local", "deepseek"}:
        raise RuntimeError("ECHOMIND_HOSPITAL_PROVIDER must be local or deepseek.")
    key = ""
    if provider == "deepseek":
        key_file = os.getenv("ECHOMIND_HOSPITAL_DEEPSEEK_KEY_FILE", "").strip()
        if key_file:
            try:
                key = Path(key_file).read_text(encoding="utf-8-sig").strip()
            except (OSError, UnicodeError):
                raise RuntimeError("Cannot read the configured hospital DeepSeek key file.") from None
        else:
            key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set DEEPSEEK_API_KEY or ECHOMIND_HOSPITAL_DEEPSEEK_KEY_FILE to enable DeepSeek.")

    redis_url = os.environ["ECHOMIND_HOSPITAL_REDIS_URL"]
    chroma_host = os.environ["ECHOMIND_HOSPITAL_CHROMA_HOST"]
    chroma_port = int(os.getenv("ECHOMIND_HOSPITAL_CHROMA_PORT", "8000"))
    redis_client = Redis.from_url(redis_url, socket_timeout=3, socket_connect_timeout=3)
    redis_client.ping()
    guides = HospitalGuideSearch.open(host=chroma_host, port=chroma_port)
    public_guides = None
    if _public_schedule_enabled():
        from workflows.shenzhen_guides import ShenzhenGuides

        try:
            public_guides = ShenzhenGuides.open(host=chroma_host, port=chroma_port)
        except Exception:
            # Official source cards remain available if the optional index cannot start.
            pass
    working_redis = AsyncRedis.from_url(redis_url, socket_timeout=3, socket_connect_timeout=3)
    try:
        history_index = HospitalHistoryIndex.open(host=chroma_host, port=chroma_port)
    except Exception:
        history_index = None

    client = None
    model_config = {}
    role_models = {}
    if key:
        from anthropic import AsyncAnthropic

        base_url = os.getenv("ECHOMIND_HOSPITAL_MODEL_BASE_URL", "").strip().rstrip("/")
        base_url = base_url or "https://api.deepseek.com/anthropic"
        endpoint = urlsplit(base_url)
        loopback = endpoint.hostname in ("localhost", "127.0.0.1", "::1")
        if (not endpoint.hostname or endpoint.username is not None or endpoint.password is not None
                or endpoint.query or endpoint.fragment or (endpoint.scheme != "https" and not (
                    loopback and endpoint.scheme == "http"
                ))):
            raise RuntimeError("The model URL must be HTTPS or local HTTP, without credentials, query or fragment.")
        model = os.getenv("ECHOMIND_HOSPITAL_MODEL", "").strip() or "deepseek-flash"
        role_models = {
            role: value for role in ("intent", "booking", "availability", "navigation")
            if (value := os.getenv(f"ECHOMIND_HOSPITAL_{role.upper()}_MODEL", "").strip())
        }
        model_config = {"chat_model": model, "chat_role_models": role_models,
                        "chat_endpoint_sha256": sha256(base_url.encode()).hexdigest()}
        client = AsyncAnthropic(
            base_url=base_url, api_key=key, timeout=8.0, max_retries=0,
        )

    skills = SkillManager(str(Path(__file__).resolve().parents[1] / "skills" / "hospital"))
    skills.load()
    mcp_guides = None
    stack_status = {"orchestrator": "langgraph", "agent_executor": "langchain",
                    "knowledge": "mcp-stdio", "skills": "dynamic"}

    async def retrieve_guides(question, intent, *, model_order=(), exact=False, include_documents=False):
        if mcp_guides is None:
            raise RuntimeError("Hospital MCP connection unavailable")
        return await mcp_guides.retrieve_with_evidence(question, intent, model_order=model_order, exact=exact,
                                                       include_documents=include_documents)

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal mcp_guides
        async with AsyncExitStack() as resources:
            if client is not None:
                resources.push_async_callback(client.close)
            if hasattr(working_redis, "aclose"):
                resources.push_async_callback(working_redis.aclose)
            if hasattr(redis_client, "close"):
                resources.callback(redis_client.close)
            managed = getattr(guides, "managed", None)
            guide_options = {"managed": managed} if managed is not None else {}
            mcp_guides = await resources.enter_async_context(hospital_guide_backend(
                chroma_host, chroma_port, **guide_options,
            ))
            stack_status["mcp_protocol_version"] = mcp_guides.protocol_version
            try:
                yield
            finally:
                mcp_guides = None
                stack_status.pop("mcp_protocol_version", None)

    booking = HospitalBooking(redis_client=redis_client)
    admin_token = read_operations_token()
    handoffs = HospitalHandoffs(working_redis, booking=booking, guide_check=retrieve_guides) if admin_token else None
    route_journal = open_hospital_journal()
    stack_status["routing_journal"] = "persistent" if route_journal is not None else "disabled"
    long_memory = HospitalMemory(
        working_redis, history_index=history_index,
        profile_generator=memory_profile_generator(client, model_config.get("chat_model", "deepseek-flash")),
    )
    background_enabled = os.getenv("ECHOMIND_HOSPITAL_BACKGROUND_PROFILE_ENABLED", "").strip().lower() == "true"
    profile_background = HospitalProfileBackground(long_memory) if background_enabled and client is not None else None
    return create_app(
        booking,
        agents=HospitalAgents(retrieve_guides, retrieval_backend="mcp-stdio", deepseek_client=client,
                              deepseek_model=model_config.get("chat_model", "deepseek-flash"),
                              role_models=role_models, integrated=True, skill_manager=skills,
                              routing_journal=route_journal, managed_documents=True),
        working_redis=working_redis, lifespan=lifespan, long_memory=long_memory,
        public_guides=public_guides, skill_manager=skills, runtime_status=stack_status,
        model_config=model_config, handoffs=handoffs, profile_background=profile_background,
        rail_directory=os.getenv("ECHORAIL_DIR", "").strip() or None,
        alert_webhook=os.getenv("ECHOMIND_HOSPITAL_ALERT_WEBHOOK", "").strip(),
        guide_by_id=getattr(guides, "citation", get_guide),
        operations=create_operations_router(booking=booking, redis=working_redis,
                                            admin_token=admin_token, guides=guides, handoffs=handoffs,
                                            after_publish=lambda: mcp_guides.invalidate() if mcp_guides else None,
                                            search_status=lambda: mcp_guides.stats() if mcp_guides else {}),
    )


app = create_app()

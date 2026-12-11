"""Local appointment demo, kept separate from the credentialed service."""

import os
import re
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from uuid import UUID

from anyio import from_thread
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from memory.working_memory import append_turn, read_turns, working_key
from workflows.hospital_booking import BookingConflict, BookingNotFound, BookingUnavailable, HospitalBooking
from workflows.hospital_navigation import get_guide, grounded_advice, route_intent


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchInput(Input):
    campus: str = Field(min_length=1, max_length=40)
    department: str = Field(min_length=1, max_length=40)
    date: date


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


def create_app(booking: HospitalBooking | None = None, *, agents=None, working_redis=None) -> FastAPI:
    service = booking if booking is not None else HospitalBooking()
    app = FastAPI(title="EchoMind 门诊预约导航", version="0.1.0")

    async def fail(_request: Request, exc: Exception) -> JSONResponse:
        status = {BookingNotFound: 404, BookingConflict: 409, BookingUnavailable: 503}[type(exc)]
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    app.add_exception_handler(BookingNotFound, fail)
    app.add_exception_handler(BookingConflict, fail)
    app.add_exception_handler(BookingUnavailable, fail)

    def result(state, intent, message=None, *, slots=None, alternative_slots=None, tools=(), question="", changed_fields=()):
        if agents is None:
            advice = grounded_advice(question, intent)
            response = {
                "agent": advice["agent"],
                "message": advice["answer"] if message is None else message,
                "citations": advice["citations"],
                "trace": [
                    {"stage": "route", "intent": intent, "agent": advice["agent"]},
                    {"stage": "retrieve", "source_ids": [doc["id"] for doc in advice["citations"]],
                     "backend": "local_keywords"},
                ],
            }
        else:
            response = from_thread.run(partial(
                agent_response, state, intent, question, message, changed_fields, tools,
            ))
        return {
            **state,
            "slots": [] if slots is None else slots,
            "alternative_slots": [] if alternative_slots is None else alternative_slots,
            **response,
            "trace": [
                {"stage": "memory", "changed_fields": list(changed_fields),
                 "backend": "redis" if working_redis is not None else "in_memory"},
                *response["trace"],
                *({"stage": "tool", "name": tool} for tool in tools),
            ],
        }

    async def agent_response(state, intent, question, message, changed_fields, tools):
        from redis.exceptions import RedisError

        key = working_key("echomind-hospital-demo", state["session_id"])
        history = []
        memory_status = "ok"
        if working_redis is not None:
            try:
                history = await read_turns(working_redis, key, 8)
            except (RedisError, ValueError):
                memory_status = "unavailable"
        report = await agents.run(
            intent, question=question, context=state["context"], message=message,
            history=[{"role": turn["role"], "content": turn["content"]} for turn in history],
        )
        if working_redis is not None:
            try:
                # Persist generated administrative state, never free-form patient text.
                context = state["context"]
                content = "；".join(f"{field}={value}" for field, value in context.items() if value)
                await append_turn(working_redis, key, {
                    "role": "assistant", "content": f"{intent}。{content}。{report['message']}",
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
        return report

    @app.get("/health")
    def health():
        return {"simulation": True, "mode": "integrated" if agents is not None else "offline"}

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(Path(__file__).with_name("hospital_dashboard.html"), media_type="text/html")

    @app.get("/catalog")
    def catalog():
        return service.catalog()

    @app.get("/guides/{guide_id}")
    def guide(guide_id: str):
        doc = get_guide(guide_id)
        if doc is None:
            raise HTTPException(404, "指南不存在。")
        return doc

    @app.post("/sessions", status_code=201)
    def create_session():
        return service.new_session()

    @app.get("/sessions/{session_id}")
    def session(session_id: UUID):
        return service.state(str(session_id))

    @app.post("/sessions/{session_id}/search")
    def search(session_id: UUID, request: SearchInput):
        session_key = str(session_id)
        context = request.model_dump(mode="json")
        return availability(session_key, context)

    def availability(session_key: str, patch: dict, question: str = ""):
        try:
            previous = service.state(session_key)["context"]
            if "date" not in patch and previous["date"] and previous["date"] < service.catalog()["today"]:
                return result(service.state(session_key), "availability", "已保存的日期已过，请先选择新的就诊日期。",
                              question=question)
            state = service.update_context(session_key, **patch)
            context = state["context"]
            changed_fields = [field for field in patch if previous.get(field) != context.get(field)]
            if not all(context.get(field) for field in ("campus", "department", "date")):
                return result(state, "availability", "请补齐院区、科室和日期。已选择的条件会保留。",
                              tools=("update_context",), question=question, changed_fields=changed_fields)
            slots, alternative_slots = service.availability(**context)
        except (BookingConflict, BookingNotFound):
            raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        available = sum(slot["remaining"] > 0 for slot in slots)
        tools = ("update_context", "search_slots")
        if available:
            message = f"找到 {available} 个可选时段。"
        else:
            tools += ("search_alternative_slots",)
            message = ("当前院区已满，可查看其他院区同科室的可选时段。" if alternative_slots
                       else "该日期没有可选时段，请更换日期或院区。")
        return result(state, "availability", message, slots=slots, alternative_slots=alternative_slots,
                      tools=tools, question=question, changed_fields=changed_fields)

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
    def confirm(session_id: UUID, request: SlotInput):
        state = service.confirm(str(session_id), request.slot_id)
        return result(state, "booking", "模拟预约已确认，可查看确认单。",
                      tools=("confirm_booking",))

    @app.post("/sessions/{session_id}/reschedule")
    def reschedule(session_id: UUID, request: RescheduleInput):
        state = service.reschedule(
            str(session_id), request.booking_id, request.slot_id, request.original_slot_id,
            original_revision=request.original_revision,
        )
        return result(state, "reschedule", "模拟预约已改期，新时段已确认，原时段已释放。",
                      tools=("reschedule_booking",))

    @app.post("/sessions/{session_id}/cancel")
    def cancel(session_id: UUID, request: CancelInput):
        state = service.cancel(str(session_id), request.booking_id)
        return result(state, "cancel", "模拟预约已取消，号源已释放。",
                      tools=("cancel_booking",))

    @app.post("/sessions/{session_id}/chat")
    def chat(session_id: UUID, request: ChatInput):
        session_key = str(session_id)
        state = service.state(session_key)
        intent = route_intent(request.message)
        changes_requested = re.match(
            r"^(?:那|帮我|请|可以|能不能)*(?:改到|改成|改为|换到|换成|换个|调整到|调整为)", request.message
        )
        if intent != "availability" and not (intent == "navigation" and changes_requested):
            return result(state, intent, question=request.message)
        try:
            patch = _changes(request.message, service.catalog())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if changes_requested and not patch:
            return result(state, "availability", "请说明要改到哪个院区、科室或日期。", question=request.message)
        return availability(session_key, patch, request.message)

    return app


def create_integrated_app() -> FastAPI:
    """The Docker demo connects only to its dedicated Redis and Chroma services."""
    from redis import Redis
    from redis.asyncio import Redis as AsyncRedis

    from workflows.hospital_agents import HospitalAgents
    from workflows.hospital_navigation import HospitalGuideSearch

    redis_url = os.environ["ECHOMIND_HOSPITAL_REDIS_URL"]
    chroma_host = os.environ["ECHOMIND_HOSPITAL_CHROMA_HOST"]
    chroma_port = int(os.getenv("ECHOMIND_HOSPITAL_CHROMA_PORT", "8000"))
    redis_client = Redis.from_url(redis_url, socket_timeout=3, socket_connect_timeout=3)
    redis_client.ping()
    guides = HospitalGuideSearch.open(host=chroma_host, port=chroma_port)
    working_redis = AsyncRedis.from_url(redis_url, socket_timeout=3, socket_connect_timeout=3)
    return create_app(
        HospitalBooking(redis_client=redis_client),
        agents=HospitalAgents(guides.retrieve, retrieval_backend="chromadb"),
        working_redis=working_redis,
    )


app = create_app()

"""Operator knowledge and durable simulated human-review tasks."""

import json
import os
from hmac import compare_digest
from pathlib import Path
from time import time
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import APIRouter, Depends, HTTPException, Request
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.exceptions import RedisError, WatchError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from typing_extensions import TypedDict

from workflows.hospital_guide_store import NOTE_CODES


_PREFIX = "echomind:hospital-demo:v1:handoff:"
_QUEUE = _PREFIX + "queue"
_TTL = 7 * 24 * 60 * 60
_UPLOAD_LIMIT = 16_384
_REASONS = {"booking_state": "核对预约状态", "slot_conflict": "核对号源冲突", "guidance_question": "核对办理指南"}


def read_operations_token():
    filename = os.getenv("ECHOMIND_HOSPITAL_ADMIN_TOKEN_FILE", "").strip()
    try:
        value = Path(filename).read_text(encoding="utf-8-sig").strip() if filename else (
            os.getenv("ECHOMIND_HOSPITAL_ADMIN_TOKEN", "").strip()
        )
    except (OSError, UnicodeError) as error:
        raise RuntimeError("Cannot read the hospital operator token file.") from error
    if value and (not value.isascii() or not 24 <= len(value) <= 256 or any(ch.isspace() for ch in value)):
        raise RuntimeError("Hospital operator token must be 24–256 non-whitespace ASCII characters.")
    return value


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _GuideInput(_Input):
    topic: Literal["navigation", "availability", "booking", "cancel", "reschedule", "visit"]
    notes: list[
        Literal["confirm_fields", "check_receipt", "ask_review", "recheck_slots", "restore_on_device"]
    ] = Field(min_length=1, max_length=3)


class _GuideBatch(_Input):
    guides: list[_GuideInput] = Field(min_length=1, max_length=6)


class _HandoffInput(_Input):
    reason: Literal["booking_state", "slot_conflict", "guidance_question"]
    request_id: UUID | None = None


class _Resume(_Input):
    revision: int = Field(strict=True, ge=0)


class _Review(_Resume):
    decision: Literal["continue", "stop"]


class _HandoffTransition(TypedDict):
    status: str
    event: str
    decision: str | None


def _transition(state):
    edge = {
        ("waiting_review", "continue"): ("ready", "continue"),
        ("waiting_review", "stop"): ("stopped", "stop"),
        ("ready", "resume"): ("completed", "continue"),
    }.get((state["status"], state["event"]))
    return {"status": edge[0], "decision": edge[1]} if edge else {}


def _handoff_graph():
    graph = StateGraph(_HandoffTransition)
    graph.add_node("administrative_transition", _transition)
    graph.add_edge(START, "administrative_transition")
    graph.add_edge("administrative_transition", END)
    return graph.compile()


def _view(task):
    return {key: task[key] for key in ("id", "status", "revision", "reason", "summary", "decision", "simulation")}


class HospitalHandoffs:
    """Use Redis revisions for the checkpoints and operator queue; paths are simulation only."""

    def __init__(self, redis):
        self.redis = redis
        self.graph = _handoff_graph()

    @staticmethod
    def _task(raw, session=None):
        task = json.loads(raw) if raw else None
        if task is None or (session is not None and session != task["session"]):
            raise HTTPException(404, "未找到此模拟复核任务。")
        return task

    async def start(self, session, reason, state, request_id):
        task_id = str(uuid5(NAMESPACE_URL, f"{_PREFIX}{session}/{request_id}") if request_id else uuid4())
        task_key = _PREFIX + task_id
        context = state["context"]
        appointment = state["appointment"] or {}
        task = {
            "id": task_id, "session": session, "status": "waiting_review", "revision": 0,
            "reason": reason, "decision": None, "simulation": True,
            "summary": {
                "request": _REASONS[reason],
                "context": {name: context[name] for name in ("campus", "department", "date") if context.get(name)},
                "appointment_status": appointment.get("status", "none"),
            },
        }
        now = time()
        async with self.redis.pipeline(transaction=True) as pipe:
            await pipe.watch(task_key)
            previous = await pipe.get(task_key)
            if previous:
                old = self._task(previous, session)
                if old["reason"] != reason:
                    raise HTTPException(409, "同一请求编号已用于另外一项复核。")
                return _view(old)
            pipe.multi()
            pipe.set(task_key, json.dumps(task, ensure_ascii=False), ex=_TTL)
            pipe.zremrangebyscore(_QUEUE, "-inf", now)
            pipe.zadd(_QUEUE, {task_id: now + _TTL})
            await pipe.execute()
        return _view(task)

    async def status(self, task_id, session):
        return _view(self._task(await self.redis.get(_PREFIX + task_id), session))

    async def queue(self):
        # Terminal tasks remain individually readable until expiry, outside the review queue.
        ids = await self.redis.zrevrangebyscore(_QUEUE, "+inf", time(), start=0, num=50)
        if not ids:
            return []
        raw = await self.redis.mget([_PREFIX + (key.decode("ascii") if isinstance(key, bytes) else key) for key in ids])
        return [_view(task) for entry in raw if entry and (task := json.loads(entry))["status"] == "waiting_review"]

    async def advance(self, task_id, revision, event, session=None):
        task_key = _PREFIX + task_id
        async with self.redis.pipeline(transaction=True) as pipe:
            await pipe.watch(task_key)
            task = self._task(await pipe.get(task_key), session)
            if task["revision"] == revision + 1 and task.get("last_event") == event:
                return _view(task)
            if task["revision"] != revision:
                raise HTTPException(409, "复核任务已更新，请先读取最新状态。")
            transition = await self.graph.ainvoke({"status": task["status"], "event": event})
            if transition["status"] == task["status"]:
                raise HTTPException(409, "当前状态无法执行该复核操作。")
            task.update(status=transition["status"], decision=transition["decision"], revision=revision + 1,
                        last_event=event)
            pipe.multi()
            pipe.set(task_key, json.dumps(task, ensure_ascii=False), ex=_TTL)
            pipe.zrem(_QUEUE, task_id)
            await pipe.execute()
        return _view(task)


async def _durable(coroutine):
    try:
        return await coroutine
    except WatchError as error:
        raise HTTPException(409, "复核任务同时被更新，请先读取最新状态。") from error
    except RedisError as error:
        raise HTTPException(503, "模拟复核存储暂不可用。") from error


def create_operations_router(*, booking, redis, admin_token, guides, after_publish=None, search_status=None):
    router = APIRouter(tags=["simulated hospital operations"])
    tasks = HospitalHandoffs(redis) if admin_token else None

    def enabled():
        if tasks is None:
            raise HTTPException(503, "本实例尚未启用示例医院运营入口。")

    def operator(request: Request):
        enabled()
        value = request.headers.get("Authorization", "")
        supplied = value[7:] if value.startswith("Bearer ") else ""
        if not compare_digest(supplied.encode("utf-8"), admin_token.encode("ascii")):
            raise HTTPException(401, "缺少有效的示例医院运营凭据。", headers={"WWW-Authenticate": "Bearer"})

    def managed():
        store = getattr(guides, "managed", None)
        if store is None:
            raise HTTPException(503, "运营指南存储暂不可用。")
        return store

    @router.get("/operations/capabilities")
    def capabilities():
        return {"handoff": tasks is not None}

    @router.get("/operations/knowledge/stats", dependencies=[Depends(operator)])
    async def knowledge_stats():
        stats = await run_in_threadpool(managed().stats)
        return {**stats, "note_codes": {code: value[0] for code, value in NOTE_CODES.items()},
                "search": search_status() if search_status else {}}

    async def publish(batch):
        try:
            records = await run_in_threadpool(managed().publish, [entry.model_dump() for entry in batch.guides])
        except ValueError as error:
            raise HTTPException(422, "提交的运营指南不符合已审核模板。") from error
        if after_publish:
            after_publish()
        return {"published": records, "simulation": True}

    async def read_body(request, limit):
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > limit:
                raise HTTPException(413, "运营指南文件超过 16 KiB。")
            body.extend(part)
        return bytes(body)

    async def parse_batch(contents):
        try:
            batch = _GuideBatch.model_validate_json(contents)
        except ValidationError as error:
            raise HTTPException(422, "请提交符合格式的运营指南 JSON。") from error
        return await publish(batch)

    @router.post("/operations/knowledge/batch", dependencies=[Depends(operator)])
    async def knowledge_batch(request: Request):
        return await parse_batch(await read_body(request, _UPLOAD_LIMIT))

    @router.post("/operations/knowledge/upload", dependencies=[Depends(operator)])
    async def knowledge_upload(request: Request):
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data;"):
            raise HTTPException(415, "请用 multipart/form-data 上传运营指南文件。")
        body = await read_body(request, _UPLOAD_LIMIT + 1024)

        async def parts():
            yield body

        try:
            form = await MultiPartParser(request.headers, parts(), max_files=1, max_fields=0).parse()
        except MultiPartException as error:
            raise HTTPException(422, "请用 file 字段上传一份 UTF-8 运营指南 JSON。") from error
        try:
            file = form.get("file")
            if not isinstance(file, UploadFile):
                raise HTTPException(422, "请用 file 字段上传一份 UTF-8 运营指南 JSON。")
            contents = await file.read(_UPLOAD_LIMIT + 1)
        finally:
            await form.close()
        if len(contents) > _UPLOAD_LIMIT:
            raise HTTPException(413, "运营指南文件超过 16 KiB。")
        return await parse_batch(contents)

    @router.post("/sessions/{session_id}/handoffs", status_code=201)
    async def start_handoff(session_id: UUID, body: _HandoffInput):
        enabled()
        session = str(session_id)
        state = await run_in_threadpool(booking.state, session)
        return await _durable(tasks.start(session, body.reason, state, body.request_id))

    @router.get("/sessions/{session_id}/handoffs/{task_id}")
    async def read_handoff(session_id: UUID, task_id: UUID):
        enabled()
        return await _durable(tasks.status(str(task_id), str(session_id)))

    @router.post("/sessions/{session_id}/handoffs/{task_id}/resume")
    async def resume_handoff(session_id: UUID, task_id: UUID, body: _Resume):
        enabled()
        return await _durable(tasks.advance(str(task_id), body.revision, "resume", str(session_id)))

    @router.get("/operations/handoffs", dependencies=[Depends(operator)])
    async def handoff_queue():
        return {"tasks": await _durable(tasks.queue()), "simulation": True}

    @router.post("/operations/handoffs/{task_id}/review", dependencies=[Depends(operator)])
    async def review_handoff(task_id: UUID, body: _Review):
        return await _durable(tasks.advance(str(task_id), body.revision, body.decision))

    return router

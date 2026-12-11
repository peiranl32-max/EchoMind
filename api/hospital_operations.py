"""Operator knowledge and durable simulated human-review tasks."""

import json
import os
from datetime import date as Date
from hmac import compare_digest
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from workflows.hospital_guide_store import MAX_DOCUMENT_LENGTH, MAX_DOCUMENTS, MAX_TITLE_LENGTH, NOTE_CODES
from workflows.hospital_handoffs import HospitalHandoffs, durable_handoff


_UPLOAD_LIMIT = 16_384
_DOCUMENT_UPLOAD_LIMIT = 262_144
_GuideTopic = Literal["navigation", "availability", "booking", "cancel", "reschedule", "visit"]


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
    topic: _GuideTopic
    notes: list[
        Literal["confirm_fields", "check_receipt", "ask_review", "recheck_slots", "restore_on_device"]
    ] = Field(min_length=1, max_length=3)


class _GuideBatch(_Input):
    guides: list[_GuideInput] = Field(min_length=1, max_length=6)


class _DocumentInput(_Input):
    title: str = Field(min_length=1, max_length=MAX_TITLE_LENGTH)
    content: str = Field(min_length=1, max_length=MAX_DOCUMENT_LENGTH)
    topic: _GuideTopic = "navigation"


class _DocumentBatch(_Input):
    documents: list[_DocumentInput] = Field(min_length=1, max_length=MAX_DOCUMENTS)


class _HandoffInput(_Input):
    reason: Literal["booking_state", "slot_conflict", "guidance_question"]
    request_id: UUID | None = None


class _Resume(_Input):
    revision: int = Field(strict=True, ge=0)


class _Review(_Resume):
    decision: Literal["continue", "stop"]


class _HandoffFields(_Resume):
    campus: str | None = Field(default=None, min_length=1, max_length=40)
    department: str | None = Field(default=None, min_length=1, max_length=40)
    date: Date | None = None


def create_operations_router(*, booking, redis, admin_token, guides, after_publish=None, search_status=None, handoffs=None):
    router = APIRouter(tags=["simulated hospital operations"])
    tasks = (handoffs or HospitalHandoffs(redis, booking=booking)) if admin_token else None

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

    async def publish_documents(value):
        try:
            batch = _DocumentBatch.model_validate(value)
        except ValidationError as error:
            raise HTTPException(422, "文档需提供标题、正文和可选预约主题。") from error
        try:
            records = await run_in_threadpool(managed().import_documents, [entry.model_dump() for entry in batch.documents])
        except ValueError as error:
            raise HTTPException(422, "文档须为可公开的模拟运营资料，且符合标题和正文长度限制。") from error
        except RuntimeError as error:
            raise HTTPException(503, "运营文档存储暂不可用。") from error
        if after_publish:
            after_publish()
        return {"published": records, "added_chunks": len(records), "simulation": True}

    async def read_body(request, limit):
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > limit:
                raise HTTPException(413, "运营导入文件超过大小限制。")
            body.extend(part)
        return bytes(body)

    async def parse_batch(contents):
        try:
            value = json.loads(contents.decode("utf-8-sig"))
        except (UnicodeError, ValueError) as error:
            if len(contents) > _UPLOAD_LIMIT:
                raise HTTPException(413, "超出旧版运营指南 JSON 文件大小限制。") from error
            raise HTTPException(422, "请提交符合格式的 UTF-8 运营 JSON。") from error
        if isinstance(value, list):
            return await publish_documents({"documents": value})
        if isinstance(value, dict) and "documents" in value:
            return await publish_documents(value)
        if len(contents) > _UPLOAD_LIMIT:
            raise HTTPException(413, "运营指南文件超过 16 KiB。")
        try:
            batch = _GuideBatch.model_validate(value)
        except ValidationError as error:
            raise HTTPException(422, "请提交符合格式的运营指南 JSON。") from error
        return await publish(batch)

    @router.post("/operations/knowledge/batch", dependencies=[Depends(operator)])
    async def knowledge_batch(request: Request):
        return await parse_batch(await read_body(request, _DOCUMENT_UPLOAD_LIMIT))

    @router.post("/operations/knowledge/upload", dependencies=[Depends(operator)])
    async def knowledge_upload(request: Request, topic: _GuideTopic = "navigation"):
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data;"):
            raise HTTPException(415, "请用 multipart/form-data 上传运营指南文件。")
        body = await read_body(request, _DOCUMENT_UPLOAD_LIMIT + 8192)

        async def parts():
            yield body

        try:
            form = await MultiPartParser(request.headers, parts(), max_files=1, max_fields=0).parse()
        except MultiPartException as error:
            raise HTTPException(422, "请用 file 字段上传一份 UTF-8 的 TXT、MD 或 JSON 文件。") from error
        try:
            file = form.get("file")
            if not isinstance(file, UploadFile):
                raise HTTPException(422, "请用 file 字段上传一份 UTF-8 的 TXT、MD 或 JSON 文件。")
            filename = Path((file.filename or "").replace("\\", "/"))
            contents = await file.read(_DOCUMENT_UPLOAD_LIMIT + 1)
        finally:
            await form.close()
        if len(contents) > _DOCUMENT_UPLOAD_LIMIT:
            raise HTTPException(413, "运营导入文件超过大小限制。")
        suffix = filename.suffix.lower()
        if suffix == ".json":
            return await parse_batch(contents)
        if suffix in (".txt", ".md"):
            try:
                text = contents.decode("utf-8-sig")
            except UnicodeError as error:
                raise HTTPException(422, "文件必须是 UTF-8 文本。") from error
            return await publish_documents({"documents": [{"title": filename.stem, "content": text, "topic": topic}]})
        raise HTTPException(415, "请上传 TXT、MD 或 JSON 文件。")

    @router.post("/sessions/{session_id}/handoffs", status_code=201)
    async def start_handoff(session_id: UUID, body: _HandoffInput):
        enabled()
        session = str(session_id)
        state = await run_in_threadpool(booking.state, session)
        return await durable_handoff(tasks.start(session, body.reason, state, body.request_id))

    @router.get("/sessions/{session_id}/handoffs/current")
    async def current_handoff(session_id: UUID):
        enabled()
        session = str(session_id)
        await run_in_threadpool(booking.state, session)
        return {"task": await durable_handoff(tasks.current(session))}

    @router.get("/sessions/{session_id}/handoffs/{task_id}")
    async def read_handoff(session_id: UUID, task_id: UUID):
        enabled()
        return await durable_handoff(tasks.status(str(task_id), str(session_id)))

    @router.post("/sessions/{session_id}/handoffs/{task_id}/resume")
    async def resume_handoff(session_id: UUID, task_id: UUID, body: _Resume):
        enabled()
        return await durable_handoff(tasks.advance(str(task_id), body.revision, "resume", str(session_id)))

    @router.post("/sessions/{session_id}/handoffs/{task_id}/fields")
    async def supply_handoff_fields(session_id: UUID, task_id: UUID, body: _HandoffFields):
        enabled()
        fields = body.model_dump(mode="json", exclude={"revision"}, exclude_none=True)
        return await durable_handoff(tasks.supply_fields(str(task_id), body.revision, str(session_id), fields))

    @router.post("/sessions/{session_id}/handoffs/{task_id}/retry")
    async def retry_handoff(session_id: UUID, task_id: UUID, body: _Resume):
        enabled()
        return await durable_handoff(tasks.retry(str(task_id), body.revision, str(session_id)))

    @router.get("/operations/handoffs", dependencies=[Depends(operator)])
    async def handoff_queue():
        return {"tasks": await durable_handoff(tasks.queue()), "simulation": True}

    @router.post("/operations/handoffs/{task_id}/review", dependencies=[Depends(operator)])
    async def review_handoff(task_id: UUID, body: _Review):
        return await durable_handoff(tasks.advance(str(task_id), body.revision, body.decision))

    return router

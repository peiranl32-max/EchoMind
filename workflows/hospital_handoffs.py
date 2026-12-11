"""Revision-guarded LangGraph checkpoints for simulated administrative review."""

import json
from time import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import HTTPException
from langgraph.graph import END, START, StateGraph
from redis.exceptions import RedisError, WatchError
from typing_extensions import TypedDict

from workflows.hospital_handoff_checks import (
    TRANSIENT_CHECK_ERRORS,
    check_review,
    is_review_followup,
    missing_fields,
    review_context,
    review_reason,
    review_reply,
    review_topic,
)


_PREFIX = "echomind:hospital-demo:v1:handoff:"
_QUEUE = _PREFIX + "queue"
_CURRENT = _PREFIX + "current:"
_TTL = 7 * 24 * 60 * 60
_CHECK_LEASE = 15
_MAX_CHECK_ATTEMPTS = 3
_REASONS = {"booking_state": "核对预约状态", "slot_conflict": "核对号源冲突", "guidance_question": "核对办理指南"}
_TERMINAL = {"completed", "stopped"}


class _HandoffTransition(TypedDict):
    status: str
    event: str
    decision: str | None


def _transition(state):
    edge = {
        ("collecting_fields", "checked_fields"): ("checking", None),
        ("checking", "check_failed"): ("retry_required", None),
        ("checking", "check_exhausted"): ("stopped", "stop"),
        ("checking", "check_complete"): ("waiting_review", None),
        ("checking", "recollect_fields"): ("collecting_fields", None),
        ("retry_required", "retry"): ("checking", None),
        ("retry_required", "check_exhausted"): ("stopped", "stop"),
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
    fields = ("id", "status", "revision", "reason", "summary", "decision", "simulation")
    checkpoint = ("origin", "missing_fields", "attempts", "evidence", "retry_available_at")
    return {key: task[key] for key in (*fields, *checkpoint) if key in task}


def _decode_task_id(raw):
    return raw.decode("ascii") if isinstance(raw, bytes) else raw


class HospitalHandoffs:
    """Persist the read-only node before running it and require separate operator approval."""

    def __init__(self, redis, *, booking=None, guide_check=None):
        self.redis = redis
        self.booking = booking
        self.guide_check = guide_check
        self.graph = _handoff_graph()

    @staticmethod
    def _task(raw, session=None):
        task = json.loads(raw) if raw else None
        if task is None or (session is not None and session != task["session"]):
            raise HTTPException(404, "未找到此模拟复核任务。")
        return task

    async def current(self, session):
        task_id = _decode_task_id(await self.redis.get(_CURRENT + session))
        raw = await self.redis.get(_PREFIX + task_id) if task_id else None
        return _view(self._task(raw, session)) if raw else None

    @staticmethod
    def _persist(pipe, task):
        task_id = task["id"]
        pipe.set(_PREFIX + task_id, json.dumps(task, ensure_ascii=False), ex=_TTL)
        if task["status"] == "waiting_review":
            now = time()
            pipe.zremrangebyscore(_QUEUE, "-inf", now)
            pipe.zadd(_QUEUE, {task_id: now + _TTL})
        else:
            pipe.zrem(_QUEUE, task_id)

    async def start(self, session, reason, state, request_id, *, automatic_fields=None, topic=None):
        task_id = str(uuid5(NAMESPACE_URL, f"{_PREFIX}{session}/{request_id}") if request_id else uuid4())
        task_key = _PREFIX + task_id
        context = {field: value for field, value in state["context"].items() if value}
        task = {
            "id": task_id, "session": session, "status": "waiting_review", "revision": 0,
            "reason": reason, "decision": None, "simulation": True,
            "summary": {
                "request": _REASONS[reason], "context": context,
                "appointment_status": (state["appointment"] or {}).get("status", "none"),
            },
        }
        if automatic_fields is not None:
            task["summary"]["context"] = automatic_fields
            task["missing_fields"] = missing_fields(reason, automatic_fields)
            task.update(origin="chat", status="collecting_fields" if task["missing_fields"] else "checking",
                        attempts=0, topic=topic)
            if task["status"] == "checking":
                self._begin_check(task)
        current_key = _CURRENT + session
        async with self.redis.pipeline(transaction=True) as pipe:
            await pipe.watch(task_key, current_key)
            previous = await pipe.get(task_key)
            if previous:
                old = self._task(previous, session)
                if old["reason"] != reason:
                    raise HTTPException(409, "同一请求编号已用于另外一项复核。")
                return _view(old)
            if automatic_fields is not None:
                current_id = _decode_task_id(await pipe.get(current_key))
                if current_id:
                    raw = await pipe.get(_PREFIX + current_id)
                    if raw and (current := self._task(raw, session))["status"] not in _TERMINAL:
                        return _view(current)
            pipe.multi()
            self._persist(pipe, task)
            pipe.set(current_key, task_id, ex=_TTL)
            await pipe.execute()
        return await self._run_check(task) if task["status"] == "checking" else _view(task)

    @staticmethod
    def _begin_check(task):
        task["attempts"] += 1
        task["retry_available_at"] = int(time()) + _CHECK_LEASE

    async def _move(self, task, event):
        edge = await self.graph.ainvoke({"status": task["status"], "event": event})
        if edge["status"] == task["status"]:
            raise HTTPException(409, "当前状态无法执行该复核操作。")
        task.update(status=edge["status"], decision=edge["decision"])

    async def chat_turn(self, session, message, state, rule_patch, rule_error=None):
        reason = review_reason(message)
        followup = is_review_followup(message, rule_patch)
        if not reason and not followup:
            return None
        current = await durable_handoff(self.current(session))
        if current and current.get("origin") == "chat" and current["status"] not in _TERMINAL:
            if reason or current["status"] == "collecting_fields" or not rule_patch:
                if current["status"] == "collecting_fields" and rule_patch:
                    current = await durable_handoff(self.supply_fields(current["id"], current["revision"],
                                                                       session, rule_patch))
                return current, review_reply(current)
        if reason:
            # An ambiguous correction must not silently reuse the previous lookup conditions.
            context = {} if rule_error else review_context(self.booking.catalog(), {**state["context"], **rule_patch})
            task = await durable_handoff(self.start(session, reason, state, None, automatic_fields=context,
                                                    topic=review_topic(message)))
            return task, review_reply(task)
        return None

    async def status(self, task_id, session):
        return _view(self._task(await self.redis.get(_PREFIX + task_id), session))

    async def queue(self):
        ids = await self.redis.zrevrangebyscore(_QUEUE, "+inf", time(), start=0, num=50)
        if not ids:
            return []
        raw = await self.redis.mget([_PREFIX + _decode_task_id(key) for key in ids])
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
            await self._move(task, event)
            task.update(revision=revision + 1, last_event=event)
            pipe.multi()
            self._persist(pipe, task)
            await pipe.execute()
        return _view(task)

    async def supply_fields(self, task_id, revision, session, fields):
        task_key = _PREFIX + task_id
        catalog = self.booking.catalog()
        if not fields or review_context(catalog, fields) != fields:
            raise HTTPException(422, "请选择有效的模拟院区、科室和日期。")
        async with self.redis.pipeline(transaction=True) as pipe:
            await pipe.watch(task_key)
            task = self._task(await pipe.get(task_key), session)
            if (task.get("last_event") == "fields" and task.get("last_fields") == fields
                    and revision < task["revision"] <= revision + 2):
                return _view(task)
            if task["revision"] != revision or task["status"] != "collecting_fields":
                raise HTTPException(409, "请先读取最新复核状态，只有待补充任务可以修改条件。")
            context = review_context(catalog, {**task["summary"]["context"], **fields})
            task["summary"]["context"] = context
            task["missing_fields"] = missing_fields(task["reason"], context)
            task.update(revision=revision + 1, last_event="fields", last_fields=fields)
            if not task["missing_fields"]:
                await self._move(task, "checked_fields")
                self._begin_check(task)
            pipe.multi()
            self._persist(pipe, task)
            await pipe.execute()
        return await self._run_check(task) if task["status"] == "checking" else _view(task)

    async def retry(self, task_id, revision, session):
        task_key = _PREFIX + task_id
        async with self.redis.pipeline(transaction=True) as pipe:
            await pipe.watch(task_key)
            task = self._task(await pipe.get(task_key), session)
            if task.get("last_event") == "retry" and revision < task["revision"] <= revision + 2:
                return _view(task)
            if task["revision"] != revision or task["status"] not in {"checking", "retry_required"}:
                raise HTTPException(409, "请先读取最新复核状态，只有待重试的查询可以继续。")
            if task["status"] == "checking" and time() < task["retry_available_at"]:
                raise HTTPException(409, "上一次只读查询仍在进行，请稍后刷新。")
            if task["attempts"] >= _MAX_CHECK_ATTEMPTS:
                await self._move(task, "check_exhausted")
                task.pop("retry_available_at", None)
            else:
                if task["status"] == "retry_required":
                    await self._move(task, "retry")
                self._begin_check(task)
            task.update(revision=revision + 1, last_event="retry")
            pipe.multi()
            self._persist(pipe, task)
            await pipe.execute()
        return await self._run_check(task) if task["status"] == "checking" else _view(task)

    async def _run_check(self, checkpoint):
        result = None
        context = checkpoint["summary"]["context"]
        fields = missing_fields(checkpoint["reason"], review_context(self.booking.catalog(), context))
        if fields:
            event = "recollect_fields"
        else:
            try:
                result = await check_review(self.booking, self.guide_check, checkpoint["session"], checkpoint["reason"],
                                            context, topic=checkpoint.get("topic"))
                event = "check_complete"
            except TRANSIENT_CHECK_ERRORS:
                event = "check_failed" if checkpoint["attempts"] < _MAX_CHECK_ATTEMPTS else "check_exhausted"
        task_key = _PREFIX + checkpoint["id"]
        async with self.redis.pipeline(transaction=True) as pipe:
            await pipe.watch(task_key)
            task = self._task(await pipe.get(task_key), checkpoint["session"])
            if task["revision"] != checkpoint["revision"] or task["status"] != "checking":
                return _view(task)
            await self._move(task, event)
            task.update(revision=task["revision"] + 1, evidence=result, missing_fields=fields)
            task.pop("retry_available_at", None)
            pipe.multi()
            self._persist(pipe, task)
            await pipe.execute()
        return _view(task)


async def durable_handoff(coroutine):
    try:
        return await coroutine
    except WatchError as error:
        raise HTTPException(409, "复核任务同时被更新，请先读取最新状态。") from error
    except RedisError as error:
        raise HTTPException(503, "模拟复核存储暂不可用。") from error

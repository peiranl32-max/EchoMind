"""Read-only evidence gates for the simulated appointment review workflow."""

import re
from asyncio import wait_for
from datetime import date

from starlette.concurrency import run_in_threadpool

from workflows.hospital_booking import BookingUnavailable
from workflows.hospital_navigation import HospitalGuideUnavailable, get_guide


REVIEW_FIELDS = ("campus", "department", "date")
_FIELD_LABELS = dict(zip(REVIEW_FIELDS, ("院区", "科室", "日期"), strict=True))
_BOOKING = re.compile(r"预约|挂号|确认单|退号|改期")
_SLOTS = re.compile(r"抢号|号源|时段|余号")
_GUIDE = re.compile(r"指南|办理说明|规则|政策")
_MISMATCH = re.compile(r"失败|有误|不一致|有冲突|对不上|显示错误|找不到|查不到|没成功|未成功|没收到")
_REVIEW = re.compile(r"(?:请|帮我|想|需要|要|麻烦|申请|请求|要求).{0,7}(?:核对|核查|复核|核验|转人工|人工帮忙|人工介入)")
_NEGATION = re.compile(r"(?:不需要|不用|不要|别)(?:再)?(?:核查|复核|核验|核对|转人工)|(?:没有|并无|未发生)(?:失败|冲突|错误)|如果|假如|万一")
_CLINICAL = re.compile(r"症状|分诊|诊断|用药|处方|药物|如何治疗")
_GENERAL_QUESTION = re.compile(r"(?:怎么|如何|什么情况下).{0,8}(?:复核|核对|核验|核查|转人工)|什么是|可以(?:怎么|如何)")
_NEW_ACTION = re.compile(r"查号|查一下|查查|有号|可约|取消预约|帮我改期|怎么|如何|不用|不要|别改|不想|不是|除外")
_RESUME_STATUS = re.compile(r"^(?:请)?(?:继续|查看|查询|刷新)(?:这次)?(?:模拟)?(?:复核|核对|核验)(?:进度|状态)?[。！？?！]?$")


def review_reason(message):
    text = "".join(message.split())
    if _NEGATION.search(text) or _CLINICAL.search(text) or _GENERAL_QUESTION.search(text):
        return None
    if not (_REVIEW.search(text) or _MISMATCH.search(text)):
        return None
    if _GUIDE.search(text):
        return "guidance_question"
    if _SLOTS.search(text):
        return "slot_conflict"
    if _BOOKING.search(text):
        return "booking_state"
    return None


def review_topic(message):
    for pattern, topic in ((r"取消|退号", "cancel"), (r"改期", "reschedule"), (r"查号|号源", "availability"),
                           (r"预约|挂号", "booking")):
        if re.search(pattern, message):
            return topic
    return "visit"


def is_review_followup(message, fields):
    text = "".join(message.split())
    return bool(_RESUME_STATUS.fullmatch(text) or (fields and not _NEW_ACTION.search(text)))


def review_context(catalog, values):
    active = {}
    for field, collection in (("campus", "campuses"), ("department", "departments")):
        if values.get(field) in {entry["id"] for entry in catalog[collection]}:
            active[field] = values[field]
    day = values.get("date")
    if isinstance(day, str) and catalog["today"] <= day <= catalog["latest_date"]:
        try:
            if date.fromisoformat(day).isoformat() == day:
                active["date"] = day
        except ValueError:
            pass
    return active


def missing_fields(reason, context):
    return [field for field in REVIEW_FIELDS if not context.get(field)] if reason == "slot_conflict" else []


def review_reply(task):
    status = task["status"]
    if status == "collecting_fields":
        labels = "、".join(_FIELD_LABELS[field] for field in task["missing_fields"])
        return f"已开启模拟复核，请补充{labels}。已有条件会保留。"
    if status == "checking":
        return "模拟复核的只读查询尚未完成。可刷新任务状态，必要时重试查询。"
    if status == "retry_required":
        return "模拟复核的查询暂时失败，已保存进度。你可以重试这一步。"
    if status == "waiting_review":
        return "只读查询已完成，模拟复核正等待独立审批。此步骤不会更改预约。"
    if status == "ready":
        return "模拟复核已获准继续，可以在复核面板继续办理。"
    if status == "completed":
        return "模拟复核已完成，预约状态可在确认单查看。"
    return "模拟复核已停止。此任务未更改预约。"


async def check_review(booking, guide_check, session, reason, context, *, topic=None):
    if reason == "slot_conflict":
        slots, alternatives = await run_in_threadpool(booking.availability, **context)
        return {"kind": "slot_inventory", "available": sum(slot["remaining"] > 0 for slot in slots),
                "alternative_available": sum(slot["remaining"] > 0 for slot in alternatives)}
    if reason == "booking_state":
        state = await run_in_threadpool(booking.state, session)
        return {"kind": "appointment_receipt", "status": (state["appointment"] or {}).get("status", "none")}
    canonical = get_guide(topic or "visit")
    if guide_check is not None:
        evidence = await wait_for(guide_check(canonical["title"], canonical["id"], exact=True), timeout=8)
        if canonical not in evidence.citations:
            raise HospitalGuideUnavailable("No verified guide for the review.")
    return {"kind": "verified_guide", "source_id": canonical["id"]}


TRANSIENT_CHECK_ERRORS = (BookingUnavailable, HospitalGuideUnavailable, TimeoutError)

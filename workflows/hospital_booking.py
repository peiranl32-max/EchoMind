"""Simulated hospital inventory and session memory, backed by Redis when configured."""

import json

from collections.abc import Callable
from copy import deepcopy
from datetime import date as Date, datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4


HOSPITAL = "EchoMind 模拟医院"
CAMPUSES = {"east": "东院区", "west": "西院区"}
DEPARTMENTS = {"general": "全科医学科", "dental": "口腔科", "eye": "眼科"}
TIMES = ("09:00", "10:30", "14:00")
DAYPARTS = {
    "morning": ("上午", 0, 12),
    "afternoon": ("下午", 12, 18),
    "evening": ("晚上", 18, 24),
}
DAYS_AHEAD = 13
_HOSPITAL_TZ = timezone(timedelta(hours=8), "Asia/Shanghai")
_TIME_CLARIFICATION = "time_or_date"


class BookingNotFound(LookupError):
    """A session, slot or appointment could not be found."""


class BookingConflict(RuntimeError):
    """The booking operation cannot proceed in the current state."""


class BookingUnavailable(RuntimeError):
    """Redis could not complete the operation safely."""


class HospitalBooking:
    """Own the simulator's session memory and all capacity changes."""

    def __init__(
        self,
        today: Callable[[], Date] | Date | None = None,
        *,
        redis_client=None,
        namespace: str = "echomind:hospital-demo:v1",
    ):
        self._today = today if callable(today) else lambda: datetime.now(_HOSPITAL_TZ).date()
        if isinstance(today, Date):
            self._today = lambda: today
        self._lock = Lock()
        self._redis = redis_client
        self._namespace = namespace
        # shortcut: one inventory key is sufficient for the demo corpus; shard by slot at higher load.
        self._inventory_key = namespace + ":reserved"
        # shortcut: offline mode is process-local; inject Redis to share sessions and inventory.
        self._sessions: dict[str, dict] = {}
        self._reserved: dict[str, int] = {}

    def catalog(self) -> dict:
        today = self._today()
        return {
            "hospital": HOSPITAL,
            "campuses": [{"id": key, "name": name} for key, name in CAMPUSES.items()],
            "departments": [{"id": key, "name": name} for key, name in DEPARTMENTS.items()],
            "today": today.isoformat(),
            "latest_date": (today + timedelta(days=DAYS_AHEAD)).isoformat(),
        }

    def new_session(self) -> dict:
        return self._operate(str(uuid4()), create=True)

    def state(self, session_id: str) -> dict:
        return self._operate(session_id)

    def update_context(self, session_id: str, **patch: str) -> dict:
        for field, value in patch.items():
            self._validate_field(field, value)

        def update(session, _reserved):
            session.pop("pending_clarification", None)
            if any(session["context"][field] != value for field, value in patch.items()):
                session["context"].update(patch)
                session["selected_slot"] = None

        return self._operate(session_id, update)

    def set_time_clarification(self, session_id: str, pending: bool, *, expected_context=None) -> dict:
        def update(session, _reserved):
            if expected_context is not None and session["context"] != expected_context:
                return
            if pending:
                session["pending_clarification"] = _TIME_CLARIFICATION
            else:
                session.pop("pending_clarification", None)

        return self._operate(session_id, update)

    def search(self, campus: str, department: str, date: str) -> list[dict]:
        slots, _ = self.availability(campus, department, date)
        return slots

    def availability(self, campus: str, department: str, date: str, *, daypart: str | None = None) -> tuple[list[dict], list[dict]]:
        for field, value in (("campus", campus), ("department", department), ("date", date)):
            self._validate_field(field, value)

        times = TIMES
        if daypart is not None:
            if daypart not in DAYPARTS:
                raise ValueError("请选择可查询的时段。")
            _, start, end = DAYPARTS[daypart]
            times = tuple(time for time in TIMES if start <= int(time[:2]) < end)

        def read_slots(reserved):
            slots = [self._slot(f"{campus}.{department}.{date}.{time}", reserved) for time in times]
            if any(slot["remaining"] > 0 for slot in slots):
                return slots, []
            alternatives = [
                self._slot(f"{other}.{department}.{date}.{time}", reserved)
                for other in CAMPUSES if other != campus
                for time in times
            ]
            return slots, [slot for slot in alternatives if slot["remaining"] > 0]

        if self._redis is None:
            with self._lock:
                return read_slots(self._reserved)

        from redis.exceptions import RedisError

        try:
            reserved = self._load_reserved(self._redis.get(self._inventory_key))
            return read_slots(reserved)
        except (RedisError, ValueError) as exc:
            raise BookingUnavailable("模拟号源存储暂不可用。") from exc

    def select(self, session_id: str, slot_id: str) -> dict:
        def select_slot(session, reserved):
            appointment = session["appointment"]
            if appointment and appointment["status"] == "confirmed" and appointment["slot_id"] == slot_id:
                raise BookingConflict("此时段已是当前预约，请选择其他时段。")
            slot = self._slot(slot_id, reserved)
            if any(slot[field] != value for field, value in session["context"].items()):
                raise BookingConflict("所选时段与当前院区、科室或日期不一致，请重新查号。")
            self._check_available(slot)
            session["selected_slot"] = slot_id
            session.pop("pending_clarification", None)

        return self._operate(session_id, select_slot)

    def confirm(self, session_id: str, slot_id: str) -> dict:
        def confirm_slot(session, reserved):
            appointment = session["appointment"]
            if appointment and appointment["status"] == "confirmed" and appointment["slot_id"] == slot_id:
                return
            self._check_no_appointment(session)
            if session["selected_slot"] != slot_id:
                raise BookingConflict("请先选择当前要确认的时段。")
            slot = self._slot(slot_id, reserved)
            self._check_available(slot)
            reserved[slot_id] = reserved.get(slot_id, 0) + 1
            session["appointment"] = {
                "id": str(uuid4()), "status": "confirmed", "slot_id": slot_id,
                "history": [self._event("confirm", to_slot=slot)],
            }

        return self._operate(session_id, confirm_slot)

    def reschedule(
        self, session_id: str, booking_id: str, slot_id: str, original_slot_id: str, original_revision: int,
    ) -> dict:
        def move_booking(session, reserved):
            appointment = session["appointment"]
            if not appointment or appointment["id"] != booking_id:
                raise BookingNotFound("本次会话中找不到该预约。")
            if appointment["status"] != "confirmed":
                raise BookingConflict("只有已确认的预约可以改期。")
            current_slot_id = appointment["slot_id"]
            if slot_id == original_slot_id:
                raise BookingConflict("请选择与原预约不同的时段。")
            revision = appointment.get("revision", 0)
            if (
                revision == original_revision + 1
                and current_slot_id == slot_id
                and appointment.get("previous_slot_id") == original_slot_id
            ):
                return
            if current_slot_id != original_slot_id or revision != original_revision:
                raise BookingConflict("原预约已变更，请刷新确认单后重试。")
            if session["selected_slot"] != slot_id:
                raise BookingConflict("请先选择新的预约时段，原预约仍有效。")
            new_slot = self._slot(slot_id, reserved)
            self._check_available(new_slot, rescheduling=True)
            event = self._event("reschedule", from_slot=self._slot(current_slot_id, reserved), to_slot=new_slot)
            self._release(current_slot_id, reserved)
            reserved[slot_id] = reserved.get(slot_id, 0) + 1
            appointment["previous_slot_id"] = current_slot_id
            appointment["slot_id"] = slot_id
            appointment["revision"] = revision + 1
            appointment.setdefault("history", []).append(event)
            session["selected_slot"] = None

        return self._operate(session_id, move_booking)

    def cancel(self, session_id: str, booking_id: str) -> dict:
        def cancel_booking(session, reserved):
            appointment = session["appointment"]
            if not appointment or appointment["id"] != booking_id:
                raise BookingNotFound("本次会话中找不到该预约。")
            if appointment["status"] == "confirmed":
                slot_id = appointment["slot_id"]
                event = self._event("cancel", from_slot=self._slot(slot_id, reserved))
                self._release(slot_id, reserved)
                appointment["status"] = "cancelled"
                appointment.setdefault("history", []).append(event)
                session["selected_slot"] = None

        return self._operate(session_id, cancel_booking)

    def _operate(self, session_id: str, change=None, *, create: bool = False) -> dict:
        if self._redis is not None:
            return self._redis_operate(session_id, change, create=create)
        with self._lock:
            if create:
                self._sessions[session_id] = self._new_state()
            try:
                session = self._sessions[session_id]
            except KeyError as exc:
                raise BookingNotFound("预约会话不存在，请重新开始。") from exc
            if change:
                change(session, self._reserved)
            return self._snapshot(session_id, session, self._reserved)

    def _redis_operate(self, session_id: str, change, *, create: bool) -> dict:
        from redis.exceptions import RedisError, WatchError

        session_key = f"{self._namespace}:session:{session_id}"
        for _ in range(12):
            try:
                with self._redis.pipeline() as pipe:
                    if create or change:
                        pipe.watch(session_key, self._inventory_key)
                        raw_session, raw_reserved = pipe.mget(session_key, self._inventory_key)
                    else:
                        raw_session, raw_reserved = self._redis.mget(session_key, self._inventory_key)
                    session = self._load_session(raw_session, create)
                    reserved = self._load_reserved(raw_reserved)
                    if not (create or change):
                        return self._snapshot(session_id, session, reserved)

                    before_reserved = reserved.copy()
                    before_session = json.dumps(session, ensure_ascii=False)
                    if change:
                        change(session, reserved)
                    snapshot = self._snapshot(session_id, session, reserved)
                    changes = {}
                    after_session = json.dumps(session, ensure_ascii=False)
                    if create or after_session != before_session:
                        changes[session_key] = after_session
                    if reserved != before_reserved:
                        changes[self._inventory_key] = json.dumps(reserved)
                    if changes:
                        # Commit the appointment and its capacity together, even with multiple workers.
                        pipe.multi()
                        pipe.mset(changes)
                        pipe.execute()
                    return snapshot
            except WatchError:
                continue
            except (RedisError, json.JSONDecodeError) as exc:
                raise BookingUnavailable("模拟预约存储暂不可用，请刷新确认当前状态。") from exc
        raise BookingUnavailable("同时处理的模拟预约较多，请刷新后重试。")

    @staticmethod
    def _new_state() -> dict:
        return {
            "context": {"campus": None, "department": None, "date": None},
            "selected_slot": None,
            "appointment": None,
        }

    def _load_session(self, raw_session, create: bool) -> dict:
        if create:
            if raw_session is not None:
                raise BookingUnavailable("无法创建新的预约会话，请重试。")
            return self._new_state()
        if raw_session is None:
            raise BookingNotFound("预约会话不存在，请重新开始。")
        session = json.loads(raw_session)
        if (not isinstance(session, dict)
                or set(session) - {"pending_clarification"} != {"context", "selected_slot", "appointment"}
                or session.get("pending_clarification") not in (None, _TIME_CLARIFICATION)):
            raise BookingUnavailable("模拟预约会话数据不可读。")
        return session

    @staticmethod
    def _load_reserved(raw) -> dict:
        if raw is None:
            return {}
        reserved = json.loads(raw)
        if not isinstance(reserved, dict) or any(type(count) is not int or count < 1 for count in reserved.values()):
            raise BookingUnavailable("模拟号源记录不可读。")
        return reserved

    def _validate_field(self, field: str, value: str) -> None:
        if field == "campus":
            if value not in CAMPUSES:
                raise ValueError("请选择有效的院区。")
        elif field == "department":
            if value not in DEPARTMENTS:
                raise ValueError("请选择有效的科室。")
        elif field == "date":
            try:
                selected = Date.fromisoformat(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("请选择有效的日期（YYYY-MM-DD）。") from exc
            if selected.isoformat() != value:
                raise ValueError("日期格式须为 YYYY-MM-DD。")
            today = self._today()
            if not today <= selected <= today + timedelta(days=DAYS_AHEAD):
                raise ValueError("日期超出演示可预约范围，请选择目录中显示的日期。")
        else:
            raise ValueError("仅支持院区、科室和日期。")

    def _slot(self, slot_id: str, reserved: dict) -> dict:
        try:
            campus, department, date, time = slot_id.split(".")
            day = Date.fromisoformat(date)
            if day.isoformat() != date:
                raise ValueError
            campus_index = tuple(CAMPUSES).index(campus)
            department_index = tuple(DEPARTMENTS).index(department)
            time_index = TIMES.index(time)
        except (AttributeError, ValueError) as exc:
            raise BookingNotFound("找不到这个预约时段，请重新查号。") from exc
        capacity = (1 + campus_index + department_index + time_index) % 3
        return {
            "id": slot_id,
            "campus": campus,
            "department": department,
            "date": date,
            "time": time,
            "remaining": capacity - reserved.get(slot_id, 0),
        }

    def _snapshot(self, session_id: str, session: dict, reserved: dict) -> dict:
        selected_id = session["selected_slot"]
        appointment = session["appointment"]
        return {
            "session_id": session_id,
            "context": session["context"].copy(),
            "selected_slot": self._slot(selected_id, reserved) if selected_id else None,
            "time_clarification_pending": session.get("pending_clarification") == _TIME_CLARIFICATION,
            "appointment": {
                "id": appointment["id"],
                "status": appointment["status"],
                "revision": appointment.get("revision", 0),
                "slot": self._slot(appointment["slot_id"], reserved),
                "history": deepcopy(appointment.get("history", [])),
            } if appointment else None,
        }

    @staticmethod
    def _event(action: str, *, from_slot: dict | None = None, to_slot: dict | None = None) -> dict:
        return {
            "action": action,
            "at": datetime.now(timezone.utc).isoformat(),
            "from_slot": {key: value for key, value in from_slot.items() if key != "remaining"} if from_slot else None,
            "to_slot": {key: value for key, value in to_slot.items() if key != "remaining"} if to_slot else None,
        }

    @staticmethod
    def _release(slot_id: str, reserved: dict) -> None:
        count = reserved.get(slot_id, 0)
        if count < 1:
            raise BookingUnavailable("模拟预约与号源记录不一致，暂无法释放号源。")
        if count > 1:
            reserved[slot_id] = count - 1
        else:
            del reserved[slot_id]

    def _check_available(self, slot: dict, *, rescheduling: bool = False) -> None:
        original_kept = "原预约仍有效。" if rescheduling else ""
        try:
            self._validate_field("date", slot["date"])
        except ValueError as exc:
            raise BookingConflict(f"该时段已超出当前可预约范围，请重新查号。{original_kept}") from exc
        if slot["remaining"] <= 0:
            raise BookingConflict(f"该时段已满，请重新查号并选择其他时段。{original_kept}")

    @staticmethod
    def _check_no_appointment(session: dict) -> None:
        appointment = session["appointment"]
        if appointment and appointment["status"] == "confirmed":
            raise BookingConflict("本次会话已有一笔确认预约，请使用改期。")

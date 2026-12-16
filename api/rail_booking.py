"""The explicit reschedule POST is the approval boundary. Never called by chat."""
import sqlite3
from pathlib import Path

from echorail.applications import hospital, move_applied, move_ready, original_booking
from echorail.journal import Journal, TaskBusy, digest
from echorail.runtime import Runtime
from workflows.hospital_booking import BookingConflict, BookingNotFound, BookingUnavailable, HospitalBooking


class _BoundSession:
    """Keep the session bearer out of checkpoints, receipts and traces."""

    def __init__(self, service, session_id):
        self.service = service
        self.session_id = session_id

    def _resolve(self, alias):
        if alias != digest(self.session_id):
            raise BookingNotFound("本次会话中找不到该预约。")
        return self.session_id

    def state(self, session_id):
        return self.service.state(self._resolve(session_id))

    def reschedule(self, session_id, **args):
        return self.service.reschedule(session_id=self._resolve(session_id), **args)


class RailBooking:
    """Resume a button request on a single host, always rechecking live inventory."""

    def __init__(self, service: HospitalBooking, directory):
        self.service = service
        self.store = Journal(Path(directory) / "rail-booking.sqlite3")
        with self.store.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS rail_moves(
                request TEXT PRIMARY KEY, generation INTEGER NOT NULL)""")

    def reschedule(self, facts: dict) -> tuple[dict, dict]:
        try:
            # Serialize button requests for this session across the read,
            # recovery and approval phases. Redis still arbitrates inventory.
            alias = digest(facts["session_id"])
            with self.store.guard("web-" + alias):
                bound = _BoundSession(self.service, facts["session_id"])
                runtime = Runtime(self.store.path, hospital(bound))
                return self._move({**facts, "session_id": alias}, bound, runtime)
        except TaskBusy:
            raise BookingConflict("改期请求正在处理，请刷新确认单。") from None
        except (sqlite3.Error, OSError, ValueError, KeyError):
            raise BookingUnavailable("改期记录暂时无法核对，请刷新确认单。") from None

    def _move(self, facts, bound, runtime):
        state = bound.state(facts["session_id"])
        current = state["appointment"]
        if not current or current["id"] != facts["booking_id"]:
            raise BookingNotFound("本次会话中找不到该预约。")
        applied = move_applied(current, facts)
        if not applied and not original_booking(current, facts):
            raise BookingConflict("原预约已变更，请刷新确认单后重试。")

        request = digest(facts)
        with self.store.connect() as db:
            row = db.execute("SELECT generation FROM rail_moves WHERE request=?", (request,)).fetchone()
        generation = row[0] if row else 0
        task = f"{request}-{generation}"
        try:
            prior = runtime.inspect(task)
        except KeyError:
            prior = None
        if prior is not None:
            if (prior["status"] == "completed" and prior["answer"] == {"ok": False, "reason": "conflict"}
                    and move_ready(state, facts)):
                # A distinct button press after a *known* conflict can now
                # succeed. Never bypass an uncertain write or a pending task.
                generation += 1
                with self.store.connect() as db, db:
                    db.execute("INSERT OR REPLACE INTO rail_moves VALUES (?,?)", (request, generation))
                task, prior = f"{request}-{generation}", None

        if prior is not None:
            report = runtime.resume(task)
        elif applied:
            # Already committed before the harness was enabled.
            report = {"status": "completed", "steps": 0, "tool_calls": 0, "checks": 0}
        else:
            report = runtime.start(task, facts)
        if report["status"] == "approval":
            pending = report["approval"]
            if pending["tool"] != "reschedule_booking" or pending["arguments"] != facts:
                raise BookingUnavailable("改期确认信息不一致，请刷新确认单。")
            report = runtime.resume(task, approve=True, approval_key=pending["key"])

        fresh = bound.state(facts["session_id"])
        if not move_applied(fresh["appointment"], facts):
            if report["status"] != "completed":
                raise BookingUnavailable("改期结果暂时无法确认，请刷新确认单。")
            if original_booking(fresh["appointment"], facts):
                raise BookingConflict("未能改期，请重新查号并选择其他时段。原预约仍有效。")
            raise BookingConflict("原预约已变更，请刷新确认单后重试。")
        summary = {key: report[key] for key in ("status", "steps", "tool_calls", "checks")}
        return fresh, {**summary, "replayed": applied}

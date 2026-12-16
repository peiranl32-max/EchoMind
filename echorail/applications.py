"""Offline adapters around EchoMind's existing simulators.

The caller supplies trusted session/user identifiers. A model may propose an
action, but the tool bindings compare its arguments against the original task.
Neither conversation history nor a model's free text can select a new account.
"""
import re
from datetime import date

from agents.billing_fields import resolve_billing_fields
from echorail.contracts import Application, Decision, Policy, Role, Tool
from workflows.hospital_booking import BookingConflict, BookingNotFound, HospitalBooking
from workflows.mock_business import MockBusiness


def prepare_reschedule(booking: HospitalBooking) -> dict:
    """Seed a dedicated simulator only. Two sessions can race for its 09:00 seat."""
    session = booking.new_session()["session_id"]
    query = {"campus": "east", "department": "general", "date": booking.catalog()["today"]}
    booking.update_context(session, **query)
    slots = {s["time"]: s["id"] for s in booking.search(**query)}
    booking.select(session, slots["10:30"])
    original = booking.confirm(session, slots["10:30"])["appointment"]
    booking.select(session, slots["09:00"])
    return {
        "session_id": session, "booking_id": original["id"], "slot_id": slots["09:00"],
        "original_slot_id": original["slot"]["id"], "original_revision": original["revision"],
    }


def _booking_model(context: dict) -> Decision:
    results = context["results"]
    if any("_result_sha256" in result for result in results.values()):
        return Decision(answer={"ok": False, "reason": "incomplete_evidence"})
    if "reschedule_booking" in results:
        return Decision(answer=results["reschedule_booking"])
    if "read_booking" not in results:
        return Decision(tool="read_booking", arguments=context["facts"])
    if not results["read_booking"].get("ready"):
        return Decision(answer={"ok": False, "reason": "conflict"})
    return Decision(tool="reschedule_booking", arguments=context["facts"])


def original_booking(current: dict | None, args: dict) -> bool:
    return bool(
        current and current["status"] == "confirmed" and current["id"] == args["booking_id"]
        and current["revision"] == args["original_revision"]
        and current["slot"]["id"] == args["original_slot_id"]
    )


def move_ready(state: dict, args: dict) -> bool:
    current = state["appointment"]
    target = state["selected_slot"]
    return bool(
        original_booking(current, args)
        and target and target["id"] == args["slot_id"] and target["remaining"] > 0
    )


def _receipt(current: dict) -> dict:
    return {"ok": True, "slot_id": current["slot"]["id"], "revision": current["revision"]}


def move_applied(current: dict | None, args: dict) -> bool:
    """A receipt is current only for the precise, last observed transition."""
    if (not current or current["id"] != args["booking_id"] or current["status"] != "confirmed"
            or current["revision"] != args["original_revision"] + 1 or not current["history"]):
        return False
    last = current["history"][-1]
    return (last["action"] == "reschedule" and last["from_slot"]["id"] == args["original_slot_id"]
            and last["to_slot"]["id"] == current["slot"]["id"] == args["slot_id"])


def hospital(booking: HospitalBooking) -> Application:
    """A single approved, revision-bound move. No generic write access."""
    schema = {
        "session_id": str, "booking_id": str, "slot_id": str,
        "original_slot_id": str, "original_revision": int,
    }

    def bound(args, facts):
        return args == facts

    def read(args, key):
        try:
            return {"ready": move_ready(booking.state(args["session_id"]), args)}
        except BookingNotFound:
            return {"ready": False}

    def move(args, key):
        # HospitalBooking already atomically compares the original revision,
        # source and destination, and deduplicates this exact transition.
        try:
            return _receipt(booking.reschedule(**args)["appointment"])
        except (BookingConflict, BookingNotFound):
            return {"ok": False, "reason": "conflict"}

    def reconcile(args, key):
        state = booking.state(args["session_id"])
        current = state["appointment"]
        if move_ready(state, args):
            return None  # The business transaction will check again under lock.
        if original_booking(current, args):
            return {"ok": False, "reason": "conflict"}
        if move_applied(current, args):
            return _receipt(current)
        raise RuntimeError("Cannot verify the requested appointment transition")

    tools = {
        "read_booking": Tool(read, schema=schema, bind=bound),
        "reschedule_booking": Tool(move, write=True, reconcile=reconcile, schema=schema, bind=bound),
    }
    return Application(
        name="hospital", role="booking", model=_booking_model, tools=tools,
        policy=Policy(allowed_tools=tuple(tools), approval_required=("reschedule_booking",)),
    )


def _order_id(view: dict) -> str | None:
    order = view["fields"]["order_id"]
    if order["status"] != "provided":
        return None
    return order["values"][0]["value"]


def _fields_model(context: dict) -> Decision:
    view = resolve_billing_fields([], context["facts"]["message"])
    order_id = _order_id(view)
    if order_id is None:
        return Decision(answer={"ok": False, "reason": "order_required"})
    claims, unresolved = {}, []
    # The legacy 'date' projection may describe a purchase. Keep typed dates.
    for name in ("amount", "payment_channel", "purchase_date", "payment_date"):
        field = view["date_fields" if name.endswith("_date") else "fields"][name]
        if field["status"] == "missing":
            continue
        if field["status"] == "conflict":
            unresolved.append(name)
            continue
        value = field["values"][0]["value"]
        if name.endswith("_date"):
            try:
                value = date(*map(int, re.findall(r"\d+", value))).isoformat()
            except (TypeError, ValueError):
                unresolved.append(name)
                continue
        claims[name] = value
    if view["date_fields"]["unknown_date"]["status"] != "missing":
        unresolved.append("unknown_date")
    return Decision(delegate="billing_lookup", handoff={
        "order_id": order_id, "claims": claims, "unresolved": unresolved,
    })


def _billing_model(context: dict) -> Decision:
    handoff, results = context["handoff"], context["results"]
    if any("_result_sha256" in result for result in results.values()):
        return Decision(answer={"ok": False, "reason": "incomplete_evidence"})
    args = {"user_id": context["facts"]["user_id"], "order_id": handoff["order_id"]}
    if "lookup_order" not in results:
        return Decision(tool="lookup_order", arguments=args)
    order = results["lookup_order"]
    if not order["found"]:
        return Decision(answer={"ok": False, "reason": "not_found"})
    if "lookup_transactions" not in results:
        return Decision(tool="lookup_transactions", arguments=args)
    count = len(results["lookup_transactions"]["transactions"])
    mismatches = [key for key, value in handoff["claims"].items() if order["record"][key] != value]
    unresolved = handoff["unresolved"]
    return Decision(answer={
        "ok": True, "order_id": args["order_id"], "transaction_count": count,
        "mismatches": mismatches, "unresolved": unresolved,
        "review_required": bool(mismatches or unresolved or count > 1),
    })


def support(business: MockBusiness | None = None) -> Application:
    """Read-only billing check. Multiple transactions only justify review."""
    if business is None:
        business = MockBusiness()

    def bound(args, facts):
        # A delegate cannot grant itself permission to see another order.
        return (args["user_id"] == facts["user_id"]
                and args["order_id"] == _order_id(resolve_billing_fields([], facts["message"])))

    def lookup(fn):
        return Tool(
            lambda args, key: fn(**args), schema={"user_id": str, "order_id": str},
            bind=bound,
        )

    tools = {
        "lookup_order": lookup(business.lookup_order),
        "lookup_transactions": lookup(business.lookup_transactions),
    }
    return Application(
        name="support", role="fields", model=_fields_model, tools=tools,
        policy=Policy(allowed_tools=()), version="1:" + business.version,
        delegates={"billing_lookup": Role(
            model=_billing_model, policy=Policy(allowed_tools=tuple(tools)), fact_keys=("user_id",),
        )},
    )

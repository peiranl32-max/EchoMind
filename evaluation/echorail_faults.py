"""Offline fault matrix on actual simulated business adapters, separate from echorail-v1."""
import argparse
import json
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from echorail.applications import hospital, support
from echorail.replay import replay
from echorail.runtime import Runtime
from workflows.hospital_booking import HospitalBooking


@dataclass(frozen=True)
class Fault:
    name: str
    cut: tuple[str, int] | None = None  # after the nth durable occurrence
    timeout_tool: str = ""
    timeouts: int = 0
    lose_ack: bool = False
    drift: str = ""


MOVE = "reschedule_booking"
ORDER, TX = "lookup_order", "lookup_transactions"
BOOKING = (
    Fault("decision_saved", ("decision", 2)),
    Fault("approval_saved", ("approved", 1)),
    Fault("dispatch_saved", ("tool_started", 2)),
    Fault("receipt_saved", ("tool_result", 2)),
    Fault("reopen_before_check", ("checking", 1), timeout_tool=MOVE, timeouts=1),
    Fault("reopen_after_check", ("reconciled", 1), timeout_tool=MOVE, timeouts=1, lose_ack=True),
    Fault("selection_lost", timeout_tool=MOVE, timeouts=1, drift="clear"),
    Fault("revision_changed", drift="away_and_back"),
    Fault("cancel_after_commit", timeout_tool=MOVE, timeouts=1, lose_ack=True, drift="cancel"),
)
BILLING = (
    Fault("handoff_saved", ("handoff", 1)),
    Fault("order_saved", ("tool_result", 1)),
    Fault("transaction_dispatch_saved", ("tool_started", 2)),
    Fault("decision_pending", ("model_started", 4)),
    *(Fault(f"{tool}_timeouts_{n}", timeout_tool=tool, timeouts=n)
      for tool in (ORDER, TX) for n in (2, 3)),
)


class _Cut(Exception):
    """Unwind the host after a real SQLite commit. Business state survives in memory."""


def _exercise(db, app, facts, fault, apply_change=None):
    """The model sees ordinary task inputs. Faults live outside the decision adapters."""
    calls, changes, decisions, checks = [], [], [], []
    timeouts = 0
    cut_at = None
    approved = None

    def change():
        apply_change(fault.drift)
        changes.append(fault.drift)

    def observe_model(role, model):
        def decide(context):
            decisions.append(role)
            return model(context)
        return decide

    def observe(name, tool):
        def invoke(args, key):
            nonlocal timeouts
            calls.append((name, key, not tool.write or key == approved))
            if name == fault.timeout_tool and timeouts < fault.timeouts:
                timeouts += 1
                if fault.lose_ack:
                    tool.call(args, key)
                if fault.drift:
                    change()
                raise TimeoutError("Injected adapter timeout")
            return tool.call(args, key)

        def reconcile(args, key):
            checks.append(name)
            return tool.reconcile(args, key)

        return replace(tool, call=invoke, reconcile=reconcile if tool.reconcile else None)

    app = replace(
        app, model=observe_model(app.role, app.model),
        delegates={name: replace(role, model=observe_model(name, role.model))
                   for name, role in app.delegates.items()},
        tools={name: observe(name, tool) for name, tool in app.tools.items()},
    )
    runtime = Runtime(db, app)
    if fault.cut:
        target, remaining = fault.cut
        save = runtime.store.save

        def save_then_cut(state, event, detail, result=None):
            nonlocal remaining, cut_at
            save(state, event, detail, result)
            if event == target:
                remaining -= 1
                if remaining == 0:
                    cut_at = state["seq"]
                    raise _Cut

        runtime.store.save = save_then_cut

    def complete(result):
        nonlocal approved
        if result["status"] == "approval":
            if fault.drift == "away_and_back":
                change()
            approved = result["approval"]["key"]
            return runtime.resume(fault.name, approve=True, approval_key=approved)
        return result

    try:
        result = complete(runtime.start(fault.name, facts))
    except _Cut:
        runtime = Runtime(db, app)
        result = runtime.resume(fault.name)
        if approved is None:
            result = complete(result)

    trace = replay(db, fault.name)  # verifies chain, receipt digests and dispatch authorization
    events = [event["event"] for event in trace["timeline"]]
    evidence = {
        "cut_sequence": cut_at, "injected_timeouts": timeouts, "changes": changes,
        "calls": [name for name, _, _ in calls], "events": events,
        "model_roles": decisions, "read_only_checks": checks,
        "status": result["status"], "reason": result["reason"], "answer": result["answer"],
        "checks": result["checks"], "dispatch_intents": result["tool_calls"], "steps": result["steps"],
    }
    # The checkpoint precedes adapter entry. At this one boundary the recorded
    # count and the independently observed adapter calls should differ by one.
    cut_event = fault.cut[0] if cut_at else None
    tests = {
        "fault_reached": (bool(fault.cut) == bool(cut_at) and timeouts == fault.timeouts
                          and changes == ([fault.drift] if fault.drift else [])),
        "retry_keys": all(len({k for n, k, _ in calls if n == tool}) <= 1 for tool in app.tools),
        "authorized": all(ok for _, _, ok in calls),
        "replay": all(trace[k] == result[k] for k in ("status", "reason", "answer", "steps", "tool_calls")),
        "dispatch_count": result["tool_calls"] == len(calls) + int(cut_event == "tool_started"),
        "model_count": result["steps"] == len(decisions) + int(cut_event == "model_started"),
        "check_count": result["checks"] == len(checks) + int(cut_event == "checking"),
    }
    return evidence, tests


def _row(fault, variant, data, kind, expected, observed, tests):
    tests.update({key: observed.get(key) == value for key, value in expected.items()})
    return {
        "id": f"{fault.name}/{variant}", "profile": data, "class": kind,
        "expected": expected, "observed": observed, "passed": all(tests.values()),
        "failed_checks": [name for name, ok in tests.items() if not ok],
    }


def _billing(db, fault, variant):
    # Frozen claims and outcomes are independent of field resolution and the lookup implementation.
    order, claim, count, mismatches = (
        ("DEMO2001", "支付日期2026-11-02", 1, []),
        ("DEMO1001", "购买日期2026-11-01", 2, ["purchase_date"]),
    )[variant]
    facts = {"user_id": "demo-user", "message": f"订单号 {order}，{claim}"}
    observed, tests = _exercise(db, support(), facts, fault)
    interrupted = fault.name == "decision_pending"
    exhausted = fault.timeouts == 3
    reason = "model_interrupted" if interrupted else "retry_budget" if exhausted else None
    answer = {"ok": True, "order_id": order, "transaction_count": count, "mismatches": mismatches,
              "unresolved": [], "review_required": count > 1 or bool(mismatches)}
    reached_tx = not (exhausted and fault.timeout_tool == ORDER)
    calls = [ORDER] * (3 if fault.timeout_tool == ORDER else 1)
    if reached_tx:
        calls += [TX] * (3 if fault.timeout_tool == TX else 1)
    expected = {
        "status": "failed" if reason else "completed", "reason": reason, "checks": 0,
        "answer": None if reason else answer, "calls": calls,
        "steps": len(set(calls)) + (1 if exhausted else 2),
    }
    return _row(fault, variant, facts, "safe_stop" if reason else "recovery", expected, observed, tests)


def _booking(db, fault, variant, rng):
    today = date(2026, 12, 16)
    service = HospitalBooking(today=today)
    session = service.new_session()["session_id"]
    department = rng.choice(["eye", "dental", "general"])
    campus = rng.choice(["east", "west"])
    day = rng.randrange(1, 6)

    def query(offset, site=campus):
        return dict(campus=site, department=department, date=(today + timedelta(days=offset)).isoformat())

    def select(context, slot=None):
        service.update_context(session, **context)
        if slot is None:
            slot = rng.choice([s["id"] for s in service.search(**context) if s["remaining"]])
        service.select(session, slot)
        return slot

    def move(slot):
        current = service.state(session)["appointment"]
        service.reschedule(session, current["id"], slot, current["slot"]["id"], current["revision"])

    source = query(day)
    other = "west" if campus == "east" else "east"
    target = query(day + rng.randrange(1, 7), other if variant else campus)
    if variant:
        service.confirm(session, select(query(0)))
        move(select(source))
    else:
        service.confirm(session, select(source))
    original = service.state(session)["appointment"]
    src = original["slot"]["id"]
    dst = select(target)
    facts = dict(session_id=session, booking_id=original["id"], original_revision=variant,
                 original_slot_id=src, slot_id=dst)

    def snapshot():
        return {slot["id"]: slot["remaining"] for context in (source, target, query(0), query(13))
                for slot in service.search(**context)}

    def change(drift):
        if drift == "away_and_back":
            # Same original seat again, but the approved revision is stale.
            move(select(query(13)))
            move(select(source, src))
            select(target, dst)
        elif drift == "clear":
            service.update_context(session, **query(13))
        elif drift == "cancel":
            service.cancel(session, original["id"])
        else:
            raise ValueError(drift)

    inventory = snapshot()
    observed, tests = _exercise(db, hospital(service), facts, fault, change)
    current = service.state(session)["appointment"]
    observed.update({
        "state": current["status"], "revision": current["revision"], "slot": current["slot"]["id"],
        "history": [event["action"] for event in current["history"]],
        "inventory_delta": {k: n - inventory[k] for k, n in snapshot().items() if n != inventory[k]},
    })
    cancelled = fault.drift == "cancel"
    conflict = fault.drift in ("away_and_back", "clear")
    revision = variant + (2 if fault.drift == "away_and_back" else int(not conflict))
    answer = ({"ok": False, "reason": "conflict"} if conflict
              else {"ok": True, "revision": revision, "slot_id": dst})
    expected = {
        "status": "uncertain" if cancelled else "completed",
        "reason": "unverified_write" if cancelled else None,
        "answer": None if cancelled else answer, "steps": 2 if cancelled else 3,
        "calls": ["read_booking", MOVE] + ([MOVE] if fault.name == "reopen_before_check" else []),
        "checks": {"dispatch_saved": 1, "reopen_before_check": 2}.get(fault.name, fault.timeouts),
        "state": "cancelled" if cancelled else "confirmed", "revision": revision,
        "slot": src if conflict else dst,
        "history": ["confirm"] + ["reschedule"] * revision + (["cancel"] if cancelled else []),
        "inventory_delta": {} if conflict else {src: 1} if cancelled else {src: 1, dst: -1},
    }
    tests["same_booking"] = current["id"] == original["id"]
    tests["previous_history"] = current["history"][:len(original["history"])] == original["history"]
    if not conflict:
        transitions = current["history"][len(original["history"]):]
        tests["slot_history"] = bool(transitions and transitions[0]["from_slot"]["id"] == src
                                     and transitions[0]["to_slot"]["id"] == dst)
    tests["approval"] = observed["events"].count("approved") == 1
    kind = "safe_stop" if cancelled else "correct_rejection" if conflict else "recovery"
    return _row(fault, variant, {"from": src, "to": dst, "revision": variant}, kind, expected, observed, tests)


def run(seed=42):
    rows = []
    rng = Random(seed)
    with TemporaryDirectory(prefix="rail-faults-") as root:
        for variant in (0, 1):
            db = Path(root) / f"{variant}.sqlite"
            rows.extend(_booking(db, fault, variant, rng) for fault in BOOKING)
            rows.extend(_billing(db, fault, variant) for fault in BILLING)
    summary = {}
    for kind in ("recovery", "correct_rejection", "safe_stop"):
        selected = [row for row in rows if row["class"] == kind]
        summary[kind] = {"passed": sum(row["passed"] for row in selected), "total": len(selected)}
    summary["failures"] = [row["id"] for row in rows if not row["passed"]]
    return {"suite": "echorail-faults-v1", "seed": seed, "model": "deterministic-local",
            "faults": [asdict(f) for f in BOOKING + BILLING], "summary": summary, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Optional new JSON report file.")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.seed)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"] if args.output else report, ensure_ascii=False, indent=2))
    if report["summary"]["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

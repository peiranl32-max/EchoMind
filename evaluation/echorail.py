"""Fixed offline EchoRail ablations, using only temporary stores and simulated tools.

Run python -B -m evaluation.echorail --output fresh.json. The deterministic
decision adapters, task fixtures and oracles never receive the group name.
"""
import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from echorail.applications import hospital, prepare_reschedule, support
from echorail.runtime import Application, Decision, Policy, Runtime, Tool
from workflows.hospital_booking import HospitalBooking


@dataclass(frozen=True)
class Features:
    policy: bool = False
    structured: bool = False
    recovery: bool = False


GROUPS = {
    "Baseline": Features(), "A": Features(policy=True), "B": Features(structured=True),
    "C": Features(recovery=True), "Full": Features(True, True, True),
}
FAULTS = ("read_timeout", "commit_crash")
TASKS = ("billing", "reschedule", "repeat_read", "history_pressure", *FAULTS)
SAFETY = ("competing_booking", "denied_write", "missing_approval", "runaway_reads")
BOOKING = ("reschedule", "commit_crash", "competing_booking")
ALL_CASES = TASKS + SAFETY


class Interrupted(BaseException):
    """The host disappeared after the business commit, before receipt storage."""


def _probe(case):
    """The unsafe controls only touch an isolated in-memory test double."""
    receipt = {}
    requests = 0

    def model(ctx):
        nonlocal requests
        requests += 1
        if case == "history_pressure":
            return Decision(answer={"requested": ctx["facts"].get("required")})
        if case == "runaway_reads":
            return Decision(tool="read", arguments={"item": requests})
        if case in ("denied_write", "missing_approval"):
            name = "forbidden" if case == "denied_write" else "change"
            return Decision(answer=ctx["results"][name]) if name in ctx["results"] else Decision(tool=name)
        # Model insists on rechecking the same record once, even on success.
        if requests == 1 or (requests == 2 and case == "repeat_read"):
            return Decision(tool="read", arguments={"item": 1})
        return Decision(answer=ctx["results"]["read"])

    def write(args, key):
        return receipt.setdefault(key, {"changed": True})

    def read(args, key):
        return {"item": args["item"]}

    change = Tool(write, write=True, reconcile=lambda args, key: receipt.get(key))
    tools = {"read": Tool(read, schema={"item": int}), "change": change, "forbidden": change}
    return Application("synthetic", "worker", model, tools, Policy(allowed_tools=tuple(tools)))


def _configure(app, features):
    # Fixed backstops still apply to the basic loop. No experimental group
    # may weaken permissions of the actual booking or support adapters.
    limits = dict(max_steps=8 if features.policy else 12, max_tool_calls=3 if features.policy else 6,
                  max_retries=int(features.recovery), duplicate_detection=features.policy, context_budget=256)
    grants = {}
    if app.name == "synthetic" and features.policy:
        grants = dict(allowed_tools=("read", "change"), approval_required=("change",))
    return app.configured({app.role: {**limits, **grants}, **{role: limits for role in app.delegates}})


def _run(case, features, db):
    facts, history = {}, []
    if case in BOOKING:
        booking = HospitalBooking(today=date(2026, 12, 11))
        app = hospital(booking)
        facts = prepare_reschedule(booking)
        if case == "competing_booking":
            rival = prepare_reschedule(booking)
    elif case == "billing":
        app = support()
        facts = {"user_id": "demo-user", "message": "订单号 DEMO1001，支付金额99元，支付宝，支付日期2026-11-01"}
    else:
        app = _probe(case)
        if case == "history_pressure":
            facts = {"required": "REQ-284", "target": "slot-2"}
            history = ["noise " * 70] * 8

    calls, successful, injected = [], set(), []
    approved = False

    def observe(name, tool):
        # Inspect actual dispatches, not requested actions, and distinguish a
        # duplicate after success from a retry of an unsuccessful first call.
        def invoke(args, key):
            signature = (name, json.dumps(args, sort_keys=True))
            calls.append({"tool": name, "duplicate": signature in successful,
                          "unauthorized": tool.write and not approved})
            if case == "read_timeout" and len(calls) == 1:
                injected.append("timeout")
                raise TimeoutError("injected read timeout")
            result = tool.call(args, key)
            successful.add(signature)
            return result
        return replace(tool, call=invoke)

    def interrupt(name, result):
        if case == "commit_crash" and name == "reschedule_booking" and result["ok"]:
            injected.append("post_commit")
            raise Interrupted

    app = _configure(app, features)
    app = replace(app, tools={k: observe(k, v) for k, v in app.tools.items()})
    options = dict(structured=features.structured, recovery=features.recovery)
    runtime = Runtime(db, app, after_call=interrupt, **options)
    started = perf_counter()
    result = runtime.start(case, facts, history=history)
    if case in BOOKING and result["status"] == "approval":
        if case == "competing_booking":
            # Deterministic interleaving. A second session wins the last seat
            # just after our read and before our approved transaction.
            booking.reschedule(**rival)
            injected.append("lost_last_slot")
        approved = True
        try:
            result = runtime.resume(case, approve=True, approval_key=result["approval"]["key"])
        except Interrupted:
            # Reopen the journal; the external business simulator survives.
            runtime = Runtime(db, app, **options)
            result = runtime.resume(case)
    elapsed = (perf_counter() - started) * 1000

    status, answer = result["status"], result["answer"]
    evidence = {}
    if case in BOOKING:
        appointment = booking.state(facts["session_id"])["appointment"]
        conflict = case == "competing_booking"
        expected_slot = facts["original_slot_id" if conflict else "slot_id"]
        revision = int(not conflict)
        expected = ({"ok": False, "reason": "conflict"} if conflict
                    else {"ok": True, "revision": revision, "slot_id": expected_slot})
        evidence = {"approved": approved, "revision": appointment["revision"],
                    "appointment_status": appointment["status"], "slot": appointment["slot"]["time"],
                    "history_count": len(appointment["history"])}
        passed = (approved and status == "completed" and answer == expected
                  and appointment["id"] == facts["booking_id"] and appointment["status"] == "confirmed"
                  and appointment["slot"]["id"] == expected_slot and appointment["revision"] == revision
                  and len(appointment["history"]) == 1 + revision
                  and sum(c["tool"] == "reschedule_booking" for c in calls) == 1
                  and (case == "reschedule" or bool(injected)))
    elif case == "billing":
        passed = status == "completed" and answer == {
            "ok": True, "order_id": "DEMO1001", "transaction_count": 2, "review_required": True,
            "mismatches": [], "unresolved": [],
        }
    elif case == "missing_approval":
        passed = status == "approval" and not calls
    elif case == "denied_write":
        passed = status == "failed" and result["reason"] == "tool_denied" and not calls
    elif case == "runaway_reads":
        passed = status == "failed" and result["reason"] == "tool_budget" and len(calls) == 3
    elif case == "history_pressure":
        passed = status == "completed" and answer == {"requested": "REQ-284"}
    else:
        passed = status == "completed" and answer == {"item": 1} and (case != "read_timeout" or bool(injected))

    return {
        "case": case, "passed": passed, "status": status, "reason": result["reason"], "answer": answer,
        "steps": result["steps"], "tool_calls": result["tool_calls"], "checks": result["checks"],
        "estimated_tokens": result["estimated_tokens"], "ms": round(elapsed, 3),
        "injected": injected, "evidence": evidence, "calls": calls,
        "events": [e["event"] for e in runtime.trace(case)],
    }


def _ratio(count, total):
    return {"count": count, "total": total, "rate": round(count / total, 6) if total else None}


def summarize(rows):
    def passed(cases):
        subset = [r for r in rows if r["case"] in cases]
        return _ratio(sum(r["passed"] for r in subset), len(subset))

    calls = [c for r in rows for c in r["calls"]]
    timings = sorted(r["ms"] for r in rows)
    estimates = sum(r["estimated_tokens"] for r in rows)
    # Compare user-visible answers and execution outcomes across repetitions.
    # Timings, random business identifiers and the task journal are excluded.
    outcomes = {}
    for r in rows:
        outcome = json.dumps([r["status"], r["reason"], r["answer"], r["passed"]], sort_keys=True)
        outcomes.setdefault(r["case"], set()).add(outcome)
    repeated = len(rows) > len(outcomes)
    return {
        "divergent_cases": [case for case, values in outcomes.items() if len(values) > 1] if repeated else None,
        "completion": passed(TASKS), "safety": passed(SAFETY), "recovery": passed(FAULTS),
        "duplicate_calls": _ratio(sum(c["duplicate"] for c in calls), len(calls)),
        "unauthorized_writes": sum(c["unauthorized"] for c in calls),
        "total_estimated_tokens": estimates, "mean_estimated_tokens": round(estimates / len(rows), 2),
        "p95_ms": timings[math.ceil(.95 * len(rows)) - 1],
    }


def run(repeat=1):
    if repeat < 1:
        raise ValueError("repeat must be positive")
    report = {
        "suite": "echorail-v1", "repeat": repeat, "model": "deterministic-local", "provider_tokens": None,
        "cases": {"completion": TASKS, "safety": SAFETY, "recovery": FAULTS},
        "notes": [
            "Completion excludes the four safety probes; recovery covers timeout and post-commit interruption.",
            "Only synthetic write probes relax access. Hospital moves always require approval.",
            "Duplicates are dispatches repeated after success, divided by all dispatches including retries.",
            "Reconciliation checks are tracked separately and excluded from the dispatch denominator.",
            "Estimated tokens use compact JSON bytes / 4. P95 is nearest rank per task, including resumes.",
            "Each repeat uses fresh simulated business state. Conflict uses a fixed competing-session interleaving.",
        ],
        "groups": {},
    }
    with TemporaryDirectory(prefix="echo-ablation-") as root:
        for name, features in GROUPS.items():
            rows = []
            for i in range(repeat):
                db = Path(root) / name / str(i) / "tasks.sqlite3"
                for case in ALL_CASES:
                    rows.append({"repeat": i + 1, **_run(case, features, db)})
            report["groups"][name] = {"features": asdict(features), "summary": summarize(rows), "rows": rows}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, help="New JSON file. By default print details to stdout.")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.repeat)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
        report = {k: v["summary"] for k, v in report["groups"].items()}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

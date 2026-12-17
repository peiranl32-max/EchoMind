"""Replay R35 with a fixed planner and three recovery outcomes. No network calls."""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from echorail.returns import ReturnLedger, build, cases
from echorail.runtime import Runtime


class ReceiptLost(Exception):
    """The merchant has committed, but Runtime has not recorded the result."""


def interrupt(tool, result):
    if tool == "refund":
        raise ReceiptLost


def unavailable(args, key):
    raise ConnectionError("Simulated merchant lookup failure")


def run(directory, mode):
    case = next(c for c in cases() if c["id"] == "R35")
    task = case["id"]
    db = directory / "tasks.sqlite3"

    def open_app():
        scenario = build(case, directory)
        if mode == "unavailable":
            tools = dict(scenario.app.tools)
            tools["refund"] = replace(tools["refund"], reconcile=unavailable)
            app = replace(scenario.app, tools=tools, version="offline-lookup:" + scenario.app.version)
            scenario = replace(scenario, app=app)
        return scenario

    scenario = open_app()
    runtime = Runtime(db, scenario.app, recovery=mode != "off", after_call=interrupt)
    pending = runtime.start(task, scenario.facts)["approval"]
    try:
        runtime.resume(task, approve=scenario.approve(pending), approval_key=pending["key"])
    except ReceiptLost:
        pass
    else:
        raise RuntimeError("Expected an interruption after refund")

    # Two independent stores at the same instant. The ledger read is a test
    # observation only. Runtime must obtain its own evidence through reconcile.
    ledger = ReturnLedger(directory / "remedies.sqlite3")
    before = ledger.entries()
    last = runtime.trace(task)[-1]
    if last["event"] != "tool_started" or last["tool"] != "refund" or before != [(pending["key"], case["expected"])]:
        raise RuntimeError("Unexpected merchant or runtime state at the interruption")

    reopened = Runtime(db, open_app().app, recovery=mode != "off")
    result = reopened.resume(task)
    timeline = [e["event"] for e in reopened.trace(task) if e.get("tool") == "refund"]
    dispatches = timeline.count("tool_started")
    after = ledger.entries()
    if dispatches != 1 or after != before:
        raise RuntimeError("Refund was dispatched again or the ledger changed")
    status, reason, checks = {
        "off": ("failed", "recovery_disabled", 0),
        "on": ("completed", None, 1),
        "unavailable": ("uncertain", "unverified_write", 1),
    }[mode]
    if (result["status"], result["reason"], result["checks"]) != (status, reason, checks):
        raise RuntimeError("Unexpected recovery outcome")
    if result["answer"] != (case["expected"] if mode == "on" else None):
        raise RuntimeError("Unexpected answer")
    print(f"{mode:11} {status:10} {reason or '-':18} checks={checks} dispatches={dispatches} refunds={len(after)}")
    print("  " + " -> ".join(timeline))


def demonstrate(root):
    for mode in ("off", "on", "unavailable"):
        run(root / mode, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Keep the two SQLite stores per run in a new directory")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        demonstrate(args.output)
    else:
        with TemporaryDirectory() as tmp:
            demonstrate(Path(tmp))

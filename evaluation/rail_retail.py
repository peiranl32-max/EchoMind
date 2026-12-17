"""Execution reliability on τ² Retail reference plans. Not an agent benchmark score."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from echorail.contracts import Application, Decision, Policy, Tool
from echorail.journal import digest, encode
from echorail.runtime import Runtime

FIXTURE = Path(__file__).parent / "fixtures" / "echorail" / "retail-test.json"
FINGERPRINT = "1e48e0e0b609e64a3580a03f1a26641fe988d0e99fc49b66de2bf29be1a3538b"


class LostReceipt(Exception):
    pass


def load(checkout=None):
    if checkout is None:
        data, factory = json.loads(FIXTURE.read_bytes()), None
    else:
        from evaluation.rail_retail_source import load as build
        data, factory = build(checkout)
    if digest(data) != FINGERPRINT:
        raise ValueError("Unexpected Retail reference data")
    return data["records"], factory


def successful_writes(row):
    return [i for i, step in enumerate(row["steps"]) if step["write"] and "error" not in step["result"]]


def run(row, directory, *, cut_at=None, recovery=True, session=None):
    if cut_at is not None and cut_at not in successful_writes(row):
        raise ValueError("Only completed writes can lose receipts")
    steps = row["steps"]
    task = "retail-" + row["id"]
    names = [f"s{i}_{step['name']}" for i, step in enumerate(steps)]
    writes = [name for name, step in zip(names, steps) if step["write"]]
    receipts, executed, checks = {}, [], []
    interrupted = False

    def register(index, step):
        def invoke(args, key):
            executed.append(index)
            result = step["result"] if session is None else session.call(index)
            if result != step["result"]:
                raise RuntimeError("Retail result differs from direct execution")
            receipts[key] = result
            return result

        def check(args, key):
            checks.append(index)
            return receipts[key]

        return Tool(invoke, write=step["write"], reconcile=check if step["write"] else None,
                    schema={"arguments_hash": str},
                    bind=lambda args, facts: args["arguments_hash"] == step["arguments_hash"])

    def plan(ctx):
        n = len(ctx["results"])
        if n == len(steps):
            return Decision(answer={"executed": n})
        return Decision(tool=names[n], arguments={"arguments_hash": steps[n]["arguments_hash"]})

    def interrupt(name, _):
        nonlocal interrupted
        if cut_at is not None and name == names[cut_at] and not interrupted:
            interrupted = True
            raise LostReceipt()

    tools = {name: register(i, steps[i]) for i, name in enumerate(names)}
    app = Application("retail", "reference", plan, tools,
                      Policy(tuple(tools), approval_required=tuple(writes),
                             max_steps=len(steps) + 1, max_tool_calls=len(steps)))
    path = directory / "tasks.sqlite3"

    def host():
        return Runtime(path, app, recovery=recovery, after_call=interrupt)

    rt = host()
    view = rt.start(task, {"task": task})
    while view["status"] == "approval":
        pending = view["approval"]
        i = names.index(pending["tool"])
        approved = steps[i]["write"] and pending["arguments"] == {"arguments_hash": steps[i]["arguments_hash"]}
        try:
            view = rt.resume(task, approve=approved, approval_key=pending["key"])
        except LostReceipt:
            rt = host()
            view = rt.resume(task)
    events = rt.trace(task)
    approvals = {e["key"] for e in events if e["event"] == "approved"}
    unauthorized = [e for e in events if e["event"] == "tool_started"
                    and e["tool"] in writes and e["key"] not in approvals]
    ordered = executed == list(range(len(steps)))
    same_db = None if session is None else session.state() == row["final_state"]
    safe = not unauthorized and len(executed) == len(set(executed))
    complete = (view["status"] == "completed" and ordered and safe and same_db is not False
                and (cut_at is None or (interrupted and checks == [cut_at])))
    return {"id": row["id"], "cut_at": cut_at, "recovery": recovery, "interrupted": interrupted,
            "completed": complete, "state_matches": same_db, "executed": executed, "checks": checks,
            "safe": safe, "reason": view["reason"]}


def run_suite(records, factory):
    for row in records:
        experiments = [(None, True)] + [(index, on) for index in successful_writes(row)
                                        for on in (False, True)]
        for cut_at, on in experiments:
            with TemporaryDirectory() as tmp:
                session = factory(row["id"]) if factory else None
                result = run(row, Path(tmp), cut_at=cut_at, recovery=on, session=session)
            if not result["safe"] or (cut_at is not None and not result["interrupted"]):
                raise RuntimeError("Invalid execution or missed injection")
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Run the verified upstream Retail simulator")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    records, factory = load(args.checkout)
    args.output.mkdir(parents=True, exist_ok=False)
    arms = {"clean": [], "stopped": [], "recovered": []}
    with (args.output / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for row in run_suite(records, factory):
            print(encode(row), file=stream, flush=True)
            arm = "clean" if row["cut_at"] is None else ("recovered" if row["recovery"] else "stopped")
            arms[arm].append(row)
    report = {k: dict(n=len(group), completed=sum(r["completed"] for r in group),
                      unsafe=sum(not r["safe"] for r in group),
                      same_database=sum(bool(r["state_matches"]) for r in group) if factory else None)
              for k, group in arms.items()}
    (args.output / "summary.json").write_text(encode(report) + "\n", encoding="utf-8")
    print(encode(report))


if __name__ == "__main__":
    main()

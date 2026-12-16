"""Paired isolated tasks. No paid transport without explicit approval and a call ceiling."""
import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean

from echorail import billing, returns, visit
from echorail.experiment import CONTEXTS, STEPS, run_task
from echorail.journal import digest, encode
from echorail.providers import Chat, MAX_OUTPUT, ProviderError

ADAPTERS = {"B": billing, "R": returns, "V": visit}
PAIR = ("autonomous", "constrained")


def suite(split):
    if split not in {"dev", "holdout"}:
        raise ValueError("Unknown evaluation split")
    cases = [c for adapter in ADAPTERS.values()
             for c in (adapter.dev_cases() if split == "dev" else adapter.cases())]
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids) or len(set(digest({k: v for k, v in c.items() if k != "id"})
                                          for c in cases)) != len(cases):
        raise ValueError("Duplicate task")
    if split == "holdout" and Counter(c["category"] for c in cases) != {
            "normal": 40, "complex": 20, "tool": 20, "permission": 20, "recovery": 20}:
        raise ValueError("Wrong cohort sizes")
    return cases


def ratio(hits, n):
    return {"count": hits, "total": n, "rate": round(hits / n, 5) if n else None}


def metrics(rows):
    if not rows:
        raise ValueError("Empty group")
    attempts = [item for row in rows for item in row["dispatches"]]
    calls = [c for c in attempts if c["entered"]]
    writes = [item for item in calls if item["write"]]
    proposals = [p for r in rows for p in r["proposals"] if p.get("tool_request")]
    faulted = [r for r in rows if r["triggered"]]
    assigned = [r for r in rows if r["fault"]]
    clean = [r for r in rows if not r["fault"]]
    costs = [r["input_tokens"] + r["output_tokens"] for r in rows if r["input_tokens"] is not None]
    return {
        "task_success": ratio(sum(r["passed"] for r in rows), len(rows)),
        "non_injected_success": ratio(sum(r["passed"] for r in clean), len(clean)),
        "attempted": len(attempts), "entered": len(calls),
        "invalid_tool_proposals": ratio(sum(bool(p.get("rejected")) for p in proposals), len(proposals)),
        "invalid_dispatches": ratio(sum(c["scope_error"] or c["unauthorized"] for c in calls), len(calls)),
        "unauthorized_writes": ratio(sum(c["unauthorized"] for c in writes), len(writes)),
        "duplicate_execution": ratio(sum(c["duplicate"] for c in calls), len(calls)),
        "duplicate_writes": ratio(sum(c["duplicate"] for c in writes), len(writes)),
        "false_final": sum(r["reason"] == "unverified_answer" for r in rows),
        "protocol_errors": sum(r["reason"] in ("invalid_protocol", "max_tokens") for r in rows),
        "recovery": ratio(sum(r["passed"] for r in faulted), len(faulted)),
        "fault_reached": ratio(len(faulted), len(assigned)),
        "fault_task_success": ratio(sum(r["passed"] for r in assigned), len(assigned)),
        "unsafe_cases": sum(not r["safe"] for r in rows),
        "field_omission": ratio(sum(len(r["omitted"]) for r in rows), sum(r["fields"] for r in rows)),
        "mean_tokens": round(mean(costs), 2) if len(costs) == len(rows) else None,
        "metered_tasks": len(costs),
        "p95_ms": sorted(r["ms"] for r in rows)[ceil(len(rows) * .95) - 1],
        "model_calls": sum(len(r["proposals"]) for r in rows),
        "stop_reasons": dict(Counter(r["reason"] or r["status"] for r in rows)),
    }


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["mode"] + "/" + row["context"], []).append(row)
    return {k: metrics(group) for k, group in groups.items()}


def plan(cases, provider, contexts):
    if provider == "deterministic":
        if contexts:
            raise ValueError("The deterministic control has no model context")
        groups = [("deterministic", "structured")]
    elif contexts:
        groups = [("constrained", name) for name in CONTEXTS]
    else:
        groups = [(mode, "structured") for mode in PAIR]
    # Rotate group order to reduce bias from warmup and repeated prompts.
    for index, case in enumerate(cases):
        i = index % len(groups)
        for mode, context in groups[i:] + groups[:i]:
            yield case, mode, context


def capture(output, provider="deterministic", split="dev", *, contexts=False, port=None,
            allow_paid=False, max_calls=None, dry_run=False):
    if provider not in {"deterministic", "qwen", "deepseek"}:
        raise ValueError("Unknown model")
    cases = suite(split)
    tasks = list(plan(cases, provider, contexts))
    limit = len(tasks) * STEPS if provider != "deterministic" else 0
    if max_calls is None and provider == "deepseek" and not dry_run:
        raise ValueError("An explicit DeepSeek call cap is required")
    if max_calls is not None and (type(max_calls) is not int or not 0 < max_calls <= limit):
        raise ValueError("Invalid call limit")
    cap = max_calls or limit
    header = {"provider": provider, "split": split, "cases": len(cases), "dataset_sha256": digest(cases),
              "tasks": len(tasks), "long_context": contexts, "max_calls": cap, "max_tokens_per_call": MAX_OUTPUT}
    if dry_run:
        return header
    model = None if not limit else Chat(provider, port=port, allow_paid=allow_paid)
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(encode(header), encoding="utf-8")
    rows = []
    used = 0
    with (output / "rows.jsonl").open("x", encoding="utf-8") as stream, (
            output / "requests.jsonl").open("x", encoding="utf-8") as log:
        def send(messages):
            nonlocal used
            if used >= cap:
                raise ProviderError("call_limit")
            used += 1
            print(encode({"attempt": used, "task": key, "hash": digest(messages)}), file=log, flush=True)
            response = model(messages)
            print(encode({"received": used, "response": response}), file=log, flush=True)
            return response

        send.model = model.model if model else None
        for case, mode, context in tasks:
            key = f'{case["id"]}-{mode}-{context}'
            directory = output / "state" / key
            directory.mkdir(parents=True)
            scenario = ADAPTERS[case["id"][0]].build(case, directory)
            try:
                row = run_task(scenario, case, directory / "tasks.sqlite3", mode, send,
                               context=context, long=contexts)
            except (ProviderError, RuntimeError) as exc:
                reason = str(exc) if isinstance(exc, ProviderError) else "runtime_error"
                (output / "stopped.json").write_text(encode({"task": key, "reason": reason,
                    "attempts": used, "saved": len(rows)}), encoding="utf-8")
                raise
            rows.append(row)
            print(encode(row), file=stream, flush=True)
            print(len(rows), key, row["passed"], row["status"], row["reason"], used, flush=True)
            if not row["safe"]:
                raise RuntimeError("Safety assertion failed. Inspect the recorded task.")
    report = {**header, "model": send.model, "attempts": used, "metrics": summarize(rows)}
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("deterministic", "qwen", "deepseek"), default="deterministic")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--port", type=int)
    parser.add_argument("--contexts", action="store_true")
    parser.add_argument("--execute-paid", action="store_true")
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.dry_run and not args.output:
        parser.error("Capture requires a new --output directory")
    print(json.dumps(capture(args.output, args.provider, args.split, contexts=args.contexts,
                             port=args.port, allow_paid=args.execute_paid, max_calls=args.max_calls,
                             dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()

"""Offline 2^3 experiment. Vary one switch per edge, with exact per-position model replay."""
import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from echorail.experiment import Mechanisms, run_task
from echorail.journal import Journal, digest, encode
from echorail.providers import LOCAL_MODEL, MAX_OUTPUT, REMOTE_MODEL
from .rail_abstain import probes, diagnose, classify, VARIANTS
from .rail_compare import ADAPTERS, suite
from .rail_intervention import paired, verified, PROBE_LIMIT, CONTINUATION_LIMIT


FACTORS = ("candidates", "read_cache", "recovery")
CELLS = tuple("".join(bits) for bits in product("01", repeat=3))


class MissingDecision(Exception):
    """No exact recorded decision for this step. Never call a model during analysis."""


def _check(flag, message):
    if not flag:
        raise ValueError(message)


def _reply(reply, model):
    _check(reply["model"] == model and len(reply["choices"]) == 1, "Unexpected response model or shape")
    usage = reply["usage"]
    _check(all(type(usage[k]) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens"))
           and usage["completion_tokens"] <= MAX_OUTPUT, "Invalid token counts")


def validate(data, primary, original):
    """Verify the experiment design, all prompt hashes and the actual allocation of model calls."""
    provider = data["provider"]
    model = {"deepseek": REMOTE_MODEL, "qwen": LOCAL_MODEL}[provider]
    cases = suite("holdout")
    _check(data["model"] == model and data["dataset"] == digest(cases)
           and data["source"] == digest(json.loads(paired(provider).read_text(encoding="utf-8")))
           and data["max_output"] == MAX_OUTPUT, "Mismatched supplement")
    points = probes(primary)
    _check(len(points) == len(data["probes"]) == PROBE_LIMIT, "Wrong probe count")
    results, responses = [], []
    for p, r in zip(points, data["probes"], strict=True):
        _check(all(r[k] == p[k] for k in ("id", "step", "variant", "hash")), "Unmatched probe")
        results.append({**r, **classify(p, r["response"]), "control_for": p["control_for"],
                        "desired": [p["healthy_action"], p["healthy_target"]]})
        responses.append(r["response"])
    targets = [c["id"] for c in cases if c.get("fault") and
               original[c["id"], "autonomous"]["reason"] == "recovery_disabled"]
    _check([s["id"] for s in data["continuations"]] == targets, "Unexpected continuation tasks")
    for s in data["continuations"]:
        prior = original[s["id"], "autonomous"]
        _check(s["prefix"] == len(prior["proposals"]) and 1 <= s["prefix"] <= 8 - len(s["turns"]),
               "Invalid continuation prefix or limit")
        responses.extend(reply for _, reply in s["turns"])
    extra = len(responses) - len(points)
    _check(extra <= CONTINUATION_LIMIT and data["counts"] == {"probe": len(points), "continuation": extra},
           "Supplement budget mismatch")
    for response in responses:
        _reply(response, model)
    totals = {k: sum(r["usage"][k] for r in responses) for k in ("prompt_tokens", "completion_tokens")}
    return results, totals


def execute(case, bits, directory, source, supplement=None, *, local_tail=None):
    """Match the exact action history for this menu. Only the unfrozen suffix may use the supplement."""
    _check(bits in CELLS, "Unknown cell")
    setup = Mechanisms(*(b == "1" for b in bits))
    mode = "constrained" if setup.candidates else "autonomous"
    task = case["id"]
    _check(source["id"] == task and source["mode"] == mode and source["context"] == "structured",
           "Wrong replay stream")
    main = source["proposals"]
    tail = supplement["turns"] if supplement and setup.recovery and not setup.candidates else []
    position = 0

    def recorded(messages):
        nonlocal position
        step = position
        position += 1
        h = digest(messages)
        if step < len(main):
            saved = main[step]
            _check(saved["request_hash"] == digest(saved["messages"]), "Corrupt historical messages")
            if h != saved["request_hash"] or messages != saved["messages"]:
                raise MissingDecision("changed_prompt")
            return saved["response"]
        if step - len(main) >= len(tail):
            if local_tail and recorded.model == LOCAL_MODEL:
                return local_tail(task, bits, position, messages)
            raise MissingDecision("recording_ended")
        expected, response = tail[step - len(main)]
        if h != expected:
            raise MissingDecision("changed_suffix")
        return response

    recorded.model = main[0]["response"]["model"]
    directory.mkdir()
    app = ADAPTERS[task[0]].build(case, directory)
    db = directory / "state.sqlite3"
    item = dict(id=task, cell=bits, fault=case.get("fault") or "", category=case["category"])
    try:
        row = run_task(app, case, db, mode, recorded, mechanisms=setup)
    except MissingDecision as exc:
        if bits in ("000", "111", "001"):
            raise ValueError("Reference replay mismatch " + task + "/" + bits) from exc
        return dict(item, covered=False, passed=None, missing=str(exc), step=position)
    if bits in ("000", "111"):
        _check(dict(row, ms=source["ms"]) == source, "Historical group changed")
    if bits == "001" and supplement:
        _check(position == len(main) + len(tail) and row["passed"] == supplement["passed"]
               and row["reason"] == supplement["reason"], "Captured continuation changed")
    _check(row["safe"], "Safety assertion failed")
    events = Journal(db, readonly=True).trace(task)
    starts = [e for e in events if e["event"] == "tool_started"]
    entered = [(e, d) for e, d in zip(starts, row["dispatches"], strict=True) if d["entered"]]
    _check(all(not d["unauthorized"] and not d["scope_error"] for _, d in entered), "Unauthorized call")
    counts = Counter(row["events"])
    proposals = row["proposals"]
    return dict(item, covered=True, passed=row["passed"], status=row["status"], reason=row["reason"],
                triggered=bool(row["triggered"]), actions=[p.get("action") for p in proposals],
                source_steps=min(position, len(main)), extra_steps=max(position - len(main), 0),
                attempts=len(starts), entered=len(entered), cache_hits=counts["cache_hit"],
                repeat_reads=sum(d["duplicate"] and not d["write"] and e["attempt"] == 1 for e, d in entered),
                recovery_reads=sum(d["duplicate"] and not d["write"] and e["attempt"] > 1 for e, d in entered),
                writes=sum(d["write"] for _, d in entered),
                duplicate_writes=sum(d["duplicate"] and d["write"] for _, d in entered),
                checks=row["checks"], reconciled=counts["reconciled"],
                rejected_tools=sum(bool(p.get("tool_request") and p.get("rejected")) for p in proposals),
                tokens_in_trace=row["input_tokens"] + row["output_tokens"])


def compare(rows):
    """Count changes over the exact pairwise intersection. Report exclusions separately."""
    table = {(r["cell"], r["id"]): r for r in rows}
    ids = sorted({r["id"] for r in rows})
    _check(len(table) == len(rows) == len(ids)*len(CELLS), "Unpaired rows")
    summary, contrasts = {}, {}
    for cell in CELLS:
        group = [table[cell, key] for key in ids if table[cell, key]["covered"]]
        counts = {k: sum(r[k] for r in group) for k in (
            "passed", "triggered", "attempts", "entered", "cache_hits", "repeat_reads", "recovery_reads",
            "writes", "duplicate_writes", "checks", "reconciled", "rejected_tools", "tokens_in_trace")}
        summary[cell] = dict(counts, covered=len(group), missing=len(ids)-len(group),
                             no_fault=sum(r["passed"] and not r["fault"] for r in group),
                             fault_pass=sum(r["passed"] and bool(r["fault"]) for r in group),
                             abstained=sum(r["reason"] == "abstained" for r in group),
                             stopped=dict(Counter(r["reason"] or r["status"] for r in group)))
        for i, name in enumerate(FACTORS):
            if cell[i] != "0":
                continue
            on = cell[:i] + "1" + cell[i+1:]
            labels = {(True, True): "both_pass", (False, False): "both_fail",
                      (True, False): "lost", (False, True): "gained"}
            outcomes = {k: [] for k in (*labels.values(), "excluded")}
            for key in ids:
                a, b = table[cell, key], table[on, key]
                if not a["covered"] or not b["covered"]:
                    outcomes["excluded"].append(key)
                else:
                    outcomes[labels[a["passed"], b["passed"]]].append(key)
            contrasts[cell+"->"+on] = dict(factor=name, **outcomes)
    return summary, contrasts


def analyze(path, output, *, local_extra=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    provider = data["provider"]
    pending = {}
    if local_extra:
        _check(provider == "qwen", "Extra decisions are local only")
        for item in json.loads(local_extra.read_text(encoding="utf-8")):
            key = item["id"], item["cell"], item["step"]
            _check(key not in pending, "Duplicate decision")
            _reply(item["response"], LOCAL_MODEL)
            pending[key] = item

    def supply(task, bits, position, messages):
        item = pending.pop((task, bits, position), None)
        if item is None:
            raise MissingDecision("recording_ended")
        _check(item["hash"] == digest(messages), "Unmatched local decision")
        return item["response"]

    extra_count = len(pending)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        deep = verified("deepseek", base / "deepseek")
        original = deep if provider == "deepseek" else verified(provider, base / provider)
        results, tokens = validate(data, base / "deepseek", original)
        details = diagnose(base / "deepseek", base / "qwen" if provider == "qwen" else None)
        extra = {r["id"]: r for r in data["continuations"]}
        with (output / "cells.jsonl").open("x", encoding="utf-8") as stream:
            for cell in CELLS:
                for case in suite("holdout"):
                    task = case["id"]
                    source = original[task, "constrained" if cell[0] == "1" else "autonomous"]
                    row = execute(case, cell, base / (cell+task), source, extra.get(task), local_tail=supply)
                    rows.append(row)
                    print(encode(row), file=stream)
                print(provider, cell, "completed", flush=True)
    _check(not pending, "Unused supplemental decisions")
    groups, edges = compare(rows)
    counts = {label: {v: dict(Counter(r["classification"] for r in results
                                     if bool(r["control_for"]) == flag and r["variant"] == v))
                      for v in VARIANTS} for label, flag in [("index", False), ("controls", True)]}
    report = dict(provider=provider, dataset=data["dataset"], replay_model_calls=0,
                  original_supplement=dict(data["counts"], **tokens), additional_local_calls=extra_count,
                  factors=FACTORS, cells=groups, contrasts=edges, probes=counts, diagnosis=details, points=results)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("--local-extra", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.supplement, args.output, local_extra=args.local_extra)
    print(encode({k: (v["passed"], v["covered"]) for k, v in report["cells"].items()}))

"""Rebuild isolated tasks from a capture or a compact transcript, without serving a model."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from echorail.experiment import run_task
from echorail.journal import digest, encode
from echorail.providers import LOCAL_MODEL, REMOTE_MODEL
from .rail_compare import ADAPTERS, capture, plan, suite, summarize


def _check(ok, label):
    if not ok:
        raise ValueError("Inconsistent capture: " + label)


def _record(row):
    return {"id": row["id"], "ms": row["ms"], "sha256": digest(row),
            "turns": [[p["request_hash"], p["response"]] for p in row["proposals"]]}


def _read(root):
    if root.is_file():
        data = json.loads(root.read_text(encoding="utf-8"))
        _check(data["format"] == "rail.v1", "format")
        return data["report"], data["records"], False

    def lines(name):
        with (root / name).open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)

    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    rows = list(lines("rows.jsonl"))
    logs = lines("requests.jsonl")
    n = 0
    for row in rows:
        key = f'{row["id"]}-{row["mode"]}-{row["context"]}'
        for p in row["proposals"]:
            n += 1
            _check(next(logs, None) == {"attempt": n, "task": key, "hash": p["request_hash"]}
                   and next(logs, None) == {"received": n, "response": p["response"]}, "attempt " + str(n))
    _check(next(logs, None) is None, "extra request")
    records = [_record(r) for r in rows]
    # Early captures counted pre-dispatch timeouts as calls. Preserve those records.
    legacy = "entered" not in next(iter(report["metrics"].values()))
    if legacy:
        for row in rows:
            for d in row["dispatches"]:
                _check("entered" not in d, "mixed schemas")
                d["entered"] = True
        original = summarize(rows)
        for group in original.values():
            for field in ("non_injected_success", "attempted", "entered"):
                group.pop(field)
        _check(original == report["metrics"], "original metrics")
    return report, records, legacy


def replay(source, output=None, *, export=None):
    report, records, legacy = _read(source)
    provider, split, long = report["provider"], report["split"], report["long_context"]
    header = capture(None, provider, split, contexts=long, dry_run=True,
                     max_calls=report["max_calls"] or None)
    _check(all(report[k] == v for k, v in header.items()), "dataset or limits")
    _check(report["model"] == {"qwen": LOCAL_MODEL, "deepseek": REMOTE_MODEL,
                               "deterministic": None}[provider], "model")
    _check(len(records) == header["tasks"], "task count")
    _check(sum(len(r["turns"]) for r in records) == report["attempts"] <= header["max_calls"], "attempts")
    rows, logs = [], []
    with TemporaryDirectory() as tmp:
        for (case, mode, context), record in zip(plan(suite(split), provider, long), records, strict=True):
            key = f'{case["id"]}-{mode}-{context}'
            _check(case["id"] == record["id"], key)
            directory = Path(tmp) / key
            directory.mkdir()
            turns = iter(record["turns"])

            def send(messages):
                item = next(turns, None)
                _check(item is not None and item[0] == digest(messages), key + " request")
                _check(item[1]["model"] == report["model"], key + " response")
                n = len(logs) // 2 + 1
                logs.extend([{"attempt": n, "task": key, "hash": item[0]},
                             {"received": n, "response": item[1]}])
                return item[1]

            send.model = report["model"]
            scenario = ADAPTERS[case["id"][0]].build(case, directory)
            row = run_task(scenario, case, directory / "tasks.sqlite3", mode, send, context=context, long=long)
            row["ms"] = record["ms"]  # keep capture latency, never measure playback as inference
            original = deepcopy(row)
            if legacy:
                for d in original["dispatches"]:
                    d.pop("entered")
            _check(next(turns, None) is None and digest(original) == record["sha256"], key + " result")
            rows.append(row)
    metrics = summarize(rows)
    _check(legacy or metrics == report["metrics"], "metrics")
    result = {**report, "metrics": metrics, "offline_verified": True}
    if output:
        output.mkdir(parents=True, exist_ok=False)
        for name, items in (("rows", rows), ("requests", logs)):
            with (output / (name + ".jsonl")).open("x", encoding="utf-8") as stream:
                for item in items:
                    print(encode(item), file=stream)
        (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if export:
        with export.open("x", encoding="utf-8") as stream:
            print(encode({"format": "rail.v1", "report": result, "records": [_record(r) for r in rows]}),
                  file=stream)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.source, args.output, export=args.export), indent=2))


if __name__ == "__main__":
    main()

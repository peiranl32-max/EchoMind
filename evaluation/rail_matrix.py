"""Pair verified autonomous vs constrained outcomes across available providers."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .rail_compare import PAIR, suite
from .rail_replay import replay


def matrix(sources):
    result = {"groups": {}, "comparisons": {}}
    first_requests = None
    with TemporaryDirectory() as tmp:
        for i, source in enumerate(sources):
            dest = Path(tmp) / str(i)
            report = replay(source, dest)
            provider = report["provider"]
            if provider not in ("qwen", "deepseek") or provider in result["groups"] or report["long_context"]:
                raise ValueError("Use at most one paired run per provider")
            for k in ("split", "dataset_sha256", "cases", "max_calls", "max_tokens_per_call"):
                if result.setdefault(k, report[k]) != report[k]:
                    raise ValueError("Unmatched " + k)
            scenarios = suite(report["split"])
            with (dest / "rows.jsonl").open(encoding="utf-8") as stream:
                rows = {(r["id"], r["mode"]): r for r in map(json.loads, stream)}
            # Match initial messages per task and mode. Later receipts depend on model decisions.
            initial = {key: row["proposals"][0]["request_hash"] for key, row in rows.items()}
            if first_requests is None:
                first_requests = initial
            elif initial != first_requests:
                raise ValueError("Unmatched initial messages")
            else:
                result["matched_initial_messages"] = len(initial)
            result["groups"][provider] = report["metrics"]
            comparisons = {}
            for label, subset in [("all", scenarios), ("no_injection", [c for c in scenarios if not c.get("fault")])]:
                counts = {"gained": [], "lost": [], "both_pass": [], "both_fail": []}
                for case in subset:
                    name = case["id"]
                    a, b = (rows[name, m]["passed"] for m in PAIR)
                    label_key = {(False, True): "gained", (True, False): "lost",
                                 (True, True): "both_pass", (False, False): "both_fail"}[a, b]
                    counts[label_key].append(name)
                comparisons[label] = counts
            a, b = (report["metrics"][m + "/structured"] for m in PAIR)
            for field in ("p95_ms", "mean_tokens"):
                comparisons["delta_" + field] = (None if a[field] is None or b[field] is None
                                                 else round(b[field] - a[field], 2))
            result["comparisons"][provider] = comparisons
    result["unmeasured"] = sorted({"qwen", "deepseek"} - result["groups"].keys())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    report = matrix(args.captures)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print("Verified", list(report["groups"]), "unmeasured", report["unmeasured"])

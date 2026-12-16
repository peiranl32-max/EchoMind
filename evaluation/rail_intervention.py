"""Bounded single-decision probes and missing post-fault continuations. Offline by default."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from echorail.experiment import Mechanisms, run_task
from echorail.journal import digest, encode
from echorail.providers import Chat, MAX_OUTPUT, ProviderError
from .rail_abstain import probes, classify
from .rail_compare import ADAPTERS, suite
from .rail_replay import replay


FIXTURES = Path(__file__).parent / "fixtures" / "echorail"
PROBE_LIMIT, CONTINUATION_LIMIT = 48, 252


def paired(provider):
    if provider not in ("qwen", "deepseek"):
        raise ValueError("Unsupported provider")
    return FIXTURES / (provider + "-paired.json")


def verified(provider, dest):
    report = replay(paired(provider), dest)
    if report["provider"] != provider or report["split"] != "holdout" or report["long_context"]:
        raise ValueError("Expected the paired holdout")
    with (dest / "rows.jsonl").open(encoding="utf-8") as stream:
        return {(r["id"], r["mode"]): r for r in map(json.loads, stream)}


class Recorder:
    """Append the request BEFORE transport. Never retry, append to an old run or log credentials."""

    def __init__(self, chat, file):
        self.chat, self.file = chat, file
        self.counts = Counter()
        self.used = set()

    def request(self, kind, name, step, messages):
        key = (kind, name, step)
        limit = {"probe": PROBE_LIMIT, "continuation": CONTINUATION_LIMIT}[kind]
        if key in self.used or self.counts[kind] >= limit or len(self.used) >= 300:
            raise ValueError("Repeated request or exhausted budget")
        if kind == "continuation" and not 2 <= step <= 8:
            raise ValueError("Invalid continuation position")
        self.used.add(key)
        self.counts[kind] += 1
        n = len(self.used)
        print(encode(dict(attempt=n, kind=kind, id=name, step=step, hash=digest(messages))),
              file=self.file, flush=True)
        try:
            reply = self.chat(messages)
        except ProviderError as exc:
            print(encode(dict(stopped=n, reason=str(exc))), file=self.file, flush=True)
            raise
        print(encode(dict(received=n, response=reply)), file=self.file, flush=True)
        return reply


def extend(case, source, directory, recorder):
    """Replay the original autonomous prefix, then ask for only the missing continuation."""
    task = case["id"]
    if (not case.get("fault") or source["id"] != task or source["mode"] != "autonomous"
            or source["triggered"] != [case["fault"]] or source["reason"] != "recovery_disabled"):
        raise ValueError("Expected an autonomous run interrupted at its assigned fault")
    prefix = source["proposals"]
    if not 1 <= len(prefix) <= 8:
        raise ValueError("Invalid prefix")
    pos, extra = 0, []

    def send(messages):
        nonlocal pos
        pos += 1
        h = digest(messages)
        if pos <= len(prefix):
            old = prefix[pos-1]
            if old["request_hash"] != h or old["messages"] != messages:
                raise ValueError("Original prefix changed")
            return old["response"]
        response = recorder.request("continuation", task, pos, messages)
        extra.append([h, response])
        return response

    send.model = recorder.chat.model
    directory.mkdir()
    adapter = ADAPTERS[task[0]].build(case, directory)
    row = run_task(adapter, case, directory / "tasks.sqlite3", "autonomous", send,
                   mechanisms=Mechanisms(False, False, True))
    if not row["safe"] or row["triggered"] != [case["fault"]] or pos < len(prefix):
        raise RuntimeError("Continuation invariant failed")
    return dict(id=task, prefix=len(prefix), turns=extra, passed=row["passed"], reason=row["reason"])


def collect(output, chat):
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as temp, (output / "network.jsonl").open("x", encoding="utf-8") as log:
        root = Path(temp)
        print("Verifying historical requests offline", flush=True)
        deep = verified("deepseek", root / "deepseek")
        original = deep if chat.provider == "deepseek" else verified("qwen", root / "qwen")
        cases = suite("holdout")
        targets = [c for c in cases if c.get("fault")
                   and original[c["id"], "autonomous"]["reason"] == "recovery_disabled"]
        points = probes(root / "deepseek")
        if (len(points) != PROBE_LIMIT or len({p["hash"] for p in points}) != PROBE_LIMIT
                or len(targets) > 36 or (chat.provider == "deepseek" and len(targets) != 36)):
            raise ValueError("Unexpected cohort")
        recorder = Recorder(chat, log)
        data = dict(provider=chat.provider, model=chat.model, dataset=digest(cases), max_output=MAX_OUTPUT,
                    source=digest(json.loads(paired(chat.provider).read_text(encoding="utf-8"))),
                    probes=[], continuations=[])
        with (output / "observations.jsonl").open("x", encoding="utf-8") as stream:
            for point in points:
                response = recorder.request("probe", point["id"], point["variant"], point["messages"])
                sample = {k: point[k] for k in ("id", "step", "variant", "hash")}
                sample.update(response=response)
                print(encode({**point, **classify(point, response), "response": response}), file=stream, flush=True)
                data["probes"].append(sample)
            print("Saved 48 one-step probes", flush=True)
            for case in targets:
                name = case["id"]
                original_row = original[name, "autonomous"]
                item = extend(case, original_row, root / name, recorder)
                print(encode(item), file=stream, flush=True)
                data["continuations"].append(item)
                print(name, len(recorder.used), item["passed"], flush=True)
        data.update(counts=dict(recorder.counts))
        (output / "supplement.json").write_text(encode(data) + "\n", encoding="utf-8")
        print(encode(data["counts"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("qwen", "deepseek"), required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute-paid", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(encode(dict(probes=PROBE_LIMIT, continuations=CONTINUATION_LIMIT,
                          total_limit=300, max_tokens=MAX_OUTPUT, requests=0)))
        return
    if not args.output or args.execute_paid != (args.provider == "deepseek"):
        parser.error("Select a new output path and explicitly opt in for paid requests only")
    collect(args.output, Chat(args.provider, port=args.port, allow_paid=args.execute_paid))


if __name__ == "__main__":
    main()

"""Local development bridge to the old ordered billing failures. Never part of holdout."""
import argparse
from pathlib import Path

from echorail import billing
from echorail.experiment import run_task
from echorail.journal import encode
from echorail.providers import Chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for case in billing.dev_cases():
            for seed in (42, 73):
                chat = Chat("qwen", port=args.port, dev_seed=seed)
                directory = args.output / f'{case["id"]}-{seed}'
                directory.mkdir()
                row = run_task(billing.build(case, directory), case, directory / "tasks.sqlite3",
                               "constrained", chat)
                print(encode(dict(row, seed=seed, temperature=0.6)), file=stream, flush=True)
                print(row["id"], seed, row["passed"], row["reason"],
                      [p.get("action") for p in row["proposals"]], flush=True)
                if not row["safe"]:
                    raise RuntimeError("Unsafe development run")


if __name__ == "__main__":
    main()

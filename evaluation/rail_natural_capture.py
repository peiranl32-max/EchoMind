"""Opt-in capture for the frozen natural request cohort; replay never calls this module."""
import argparse
from pathlib import Path

from echorail.journal import digest, encode
from echorail.providers import Chat, LOCAL_MODEL, REMOTE_MODEL
from evaluation.rail_natural import cases, messages


FROZEN = "93b791cf2a8bf62e76d53fab5f0c6432fb20c4cb6003ba64ef90c42a790aa5e1"


def collect(output, *, port=None, seed=None, paid_calls=None):
    items = cases()
    if len(items) != 50 or digest(items) != FROZEN:
        raise ValueError("Unexpected natural task set")
    paid = paid_calls is not None
    if paid and (port is not None or seed is not None or paid_calls != 50):
        raise ValueError("Only the frozen 50 one-shot requests are allowed")
    chat = Chat("deepseek" if paid else "qwen", port=port, allow_paid=paid, dev_seed=seed)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    with (output / "capture.jsonl").open("x", encoding="utf-8") as log:
        for item in items:
            prompt = messages(item["turns"])
            key = dict(id=item["id"], hash=digest(prompt))
            print(encode(key), file=log, flush=True)
            record = dict(**key, response=chat(prompt))
            records.append(record)
            print(encode(record), file=log, flush=True)
            if len(records) % 10 == 0:
                print("Received", len(records), flush=True)
    saved = dict(model=REMOTE_MODEL if paid else LOCAL_MODEL, dataset=FROZEN, records=records,
                 seed=seed, temperature=0 if seed is None else 0.6)
    (output / "responses.json").write_text(encode(saved) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--port", type=int)
    source.add_argument("--paid-calls", type=int, choices=(50,))
    parser.add_argument("--seed", type=int, choices=(42, 73))
    collect(**vars(parser.parse_args()))

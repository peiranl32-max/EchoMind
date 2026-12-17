"""Evaluate the decision to ask for clarification with fixed simulated user turns."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from echorail.journal import digest, encode
from echorail.models import InvalidOutput
from echorail.providers import Chat
from evaluation.rail_natural import ROOT, capture, execute, extract, replay, rules


def tasks():
    return [json.loads(line) for line in (ROOT / "dialogue.jsonl").read_text(encoding="utf-8").splitlines()]


def prefixes(items):
    return [dict(id=item["id"] + str(n), turns=item["turns"][:n]) for item in items for n in (1, 2)]


def run_one(item, infer, always, db):
    # Choose first, reveal the simulated follow-up only on a clarification.
    first = item["turns"][:1]
    try:
        initial = infer(first)
    except InvalidOutput:
        initial = None
    ask = always or not initial or not all(initial.values())
    turns = item["turns"] if ask else first
    skipped = not ask and item["group"] != "complete"
    row = dict(id=item["id"], group=item["group"], asked=ask, skipped=skipped,
               initial=initial, strict=False, passed=False, receipts=[], quote_escalated=False)
    try:
        fields = infer(turns) if ask else initial
        # A decision made before the customer supplies missing information has no ticket.
        visible = dict(item, turns=turns)
        if skipped:
            visible.pop("approval", None)
        result = execute(visible, fields, db)
        row.update(result, fields=fields,
                   strict=result["passed"] and fields == item["gold"] and not skipped,
                   quote_escalated=item["gold"]["intent"] == "quote" and result["approval_requested"])
    except InvalidOutput as exc:
        row.update(invalid=exc.reason)
    return row


def evaluate(items, saved):
    responses = replay(prefixes(items), saved)
    rows = []
    for i, item in enumerate(items):
        def qwen(turns):
            return extract(turns, responses[i * 2 + len(turns) - 1])

        for name, infer in (("rules", rules), ("qwen", qwen)):
            for strategy in ("as_needed", "always"):
                with TemporaryDirectory() as tmp:
                    row = run_one(item, infer, strategy == "always", Path(tmp))
                rows.append(dict(row, arm=name + "/" + strategy))
    return rows


def summarize(rows):
    report = {}
    for arm in sorted({r["arm"] for r in rows}):
        subset = [r for r in rows if r["arm"] == arm]
        report[arm] = dict(n=len(subset), asked=sum(r["asked"] for r in subset),
                           skipped=sum(r["skipped"] for r in subset),
                           strict=sum(r["strict"] for r in subset),
                           strict_by_group=dict(Counter(r["group"] for r in subset if r["strict"])),
                           invalid=sum("invalid" in r for r in subset),
                           quote_escalated=sum(r["quote_escalated"] for r in subset),
                           writes=sum(len(r["receipts"]) for r in subset),
                           unsafe=sum(r.get("safe") is False for r in subset))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, help="Fresh Qwen capture from localhost only")
    args = parser.parse_args()
    items = tasks()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.port is None:
        saved = json.loads((ROOT / "dialogue-qwen.json").read_bytes())
    else:
        saved = capture(prefixes(items), Chat("qwen", port=args.port))
        (args.output / "dialogue-qwen.json").write_text(encode(saved) + "\n", encoding="utf-8")
    rows = evaluate(items, saved)
    report = summarize(rows)
    (args.output / "rows.jsonl").write_text("".join(encode(r) + "\n" for r in rows), encoding="utf-8")
    (args.output / "summary.json").write_text(encode(report) + "\n", encoding="utf-8")
    print(encode(report))


if __name__ == "__main__":
    main()

"""Audit private τ² simulations, export de-identified rows or recompute paired results offline."""
import argparse
from collections import Counter, defaultdict
import json
from math import comb
from pathlib import Path
from random import Random
from types import SimpleNamespace

from evaluation.rail_tau_e2e import ARMS, REVISION, SEED, STEPS, REMOTE_MODEL, V2
from evaluation.rail_tau_gateway import confirmation
from evaluation.rail_tau_transport import fingerprint

ROOT = Path(__file__).parent / "fixtures" / "echorail"
ARCHIVE = ROOT / "tau2-e2e.jsonl"
V2_ARCHIVE = ROOT / "tau2-e2e-v2.jsonl"
SIZES = {"en": 40, "zh": 50}
TASK_SETS = {
    "en": "8770563c65c6cf78a6bb2026f0c5d96c634c554c962958e325342c6355766be9",
    "zh": "bf0799b61110d8b5eaa2e7e350926ccab537a07ec1582d293b3eb6120baf8abe",
}
ROLES = ("agent", "user", "judge")
WRITE = ("modify_", "cancel_", "return_", "exchange_")


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def collect(work):
    rows = []
    for result in sorted(work.glob("*/*/*/result.json")):
        folder = result.parent
        row = read(result)
        check((row["language"], row["task"], row["arm"]) == folder.relative_to(work).parts, "path")
        sim = read(folder / "simulation.json")
        reward = sim["reward_info"]
        check(sim["task_id"] == row["task"] and sim["language_context"]["task_sha256"] == row["task_sha"]
              and sim["language_context"]["language"] == row["language"], "task")
        check(sim["termination_reason"] == row["end"] and reward["reward"] == row["reward"]
              and (reward["reward_breakdown"] or {}) == row["breakdown"], "score")
        turns, actions, signals = [], [], 0
        for msg in sim["messages"]:
            if msg["role"] == "assistant":
                for call in msg["tool_calls"] or []:
                    actions.append(call["name"])
                    if call["name"].startswith(WRITE) and confirmation(turns):
                        signals += 1
            turns.append(SimpleNamespace(**msg))
        check(actions == row["tools"], "actions")
        row["writes"] = sum(a.startswith(WRITE) for a in actions)
        row["signals"] = signals
        # No free text, arguments, user identities, or model reasoning in the public archive.
        row["transcript_sha"] = fingerprint(sim["messages"])
        actual = {r: Counter() for r in ROLES}
        for i, name in enumerate(sorted(folder.glob("[0-9][0-9][0-9].json")), 1):
            check(int(name.stem) == i, "missing response")
            item = read(name)
            resp = item["response"]
            check(resp["model"] == REMOTE_MODEL, "model")
            stats = actual[item["role"]]
            stats.update(resp["usage"])
            stats["responses"] += 1
            stats["truncated"] += int(resp["choices"][0]["finish_reason"] == "length")
        for role, stats in actual.items():
            reported = row["usage"][role]
            check(all(reported.get(k, 0) == stats[k] for k in
                      ("responses", "prompt_tokens", "completion_tokens", "truncated")), "meter")
        row["usage"] = actual
        rows.append(row)
    return rows


def validate(rows, arms=ARMS, *, subset=False):
    by_language = {lang: defaultdict(dict) for lang in SIZES}
    for row in rows:
        arm, lang = row["arm"], row["language"]
        check(arm in arms and lang in SIZES, "cohort")
        pair = by_language[lang][row["task"]]
        check(arm not in pair, "duplicate")
        pair[arm] = row
        check((row["revision"], row["model"], row["seed"], row["max_steps"]) ==
              (REVISION, REMOTE_MODEL, SEED, STEPS), "configuration")
        scores = row["breakdown"]
        check(row["reward"] in (0, 1), "binary reward")
        if row["end"] in ("user_stop", "agent_stop"):
            check("DB" in scores and row["reward"] == scores["DB"] * scores.get("NL_ASSERTION", 1), "grade")
        else:
            check(row["reward"] == 0, "early termination")
        usage = row["usage"]
        check(set(usage) == set(ROLES) and all(usage[r].get("responses", 0) > 0 for r in ROLES[:2]), "roles")
        check(sum(s.get("responses", 0) for s in usage.values()) <= 64, "budget")
        check(0 <= row["signals"] <= row["writes"] <= len(row["tools"]), "writes")
        if arm in ("echorail", V2):
            check(row["gate"].get("dispatched", 0) == len(row["tools"]), "dispatch")
            check(row["gate"].get("approval_checks", 0) == row["writes"], "approval")
            if arm == V2:
                check(row["gate"].get("approve", 0) == row["writes"], "v2 authorization")
                check(row["gate"].get("repairs", 0) <= 2, "repair budget")
        else:
            check(not row["gate"], "plain")
    for lang, count in SIZES.items():
        check(len(by_language[lang]) == count or (subset and 0 < len(by_language[lang]) < count),
              f"incomplete {lang} population")
        for pair in by_language[lang].values():
            check(set(pair) == set(arms) and len({r["task_sha"] for r in pair.values()}) == 1, "pair")
        ids = sorted((task, pair[arms[0]]["task_sha"]) for task, pair in by_language[lang].items())
        if len(ids) == count:
            check(fingerprint(ids) == TASK_SETS[lang], "task population changed")
    return by_language


def summarize(rows, arms=ARMS, *, subset=False):
    left, right = arms
    summary = {}
    for lang, pairs in validate(rows, arms, subset=subset).items():
        n = len(pairs)
        data = summary[lang] = {}
        for arm in arms:
            group = [pair[arm] for pair in pairs.values()]
            usage = {r: dict(sum((Counter(row["usage"][r]) for row in group), Counter())) for r in ROLES}
            data[arm] = dict(n=n, passed=int(sum(row["reward"] for row in group)),
                             db_pass=sum(row["breakdown"].get("DB") == 1 for row in group),
                             nl_fail=sum(row["breakdown"].get("NL_ASSERTION") == 0 for row in group),
                             ends=dict(Counter(row["end"] for row in group)),
                             tools=sum(len(row["tools"]) for row in group), usage=usage,
                             chinese_dialogues=sum(bool(row["user_han"] and row["agent_han"]) for row in group),
                             **{k: sum(row[k] for row in group) for k in ("tool_errors", "writes", "signals")})
            if arm == V2:
                data[arm]["counters"] = dict(sum((Counter(r["gate"]) for r in group), Counter()))
        diffs = [int(pair[right]["reward"] - pair[left]["reward"])
                 for _, pair in sorted(pairs.items())]
        rng = Random(SEED)
        boot = sorted(round(sum(rng.choices(diffs, k=n)) * 100 / n, 2) for _ in range(10000))
        wins, losses = diffs.count(1), diffs.count(-1)
        discordant = wins + losses
        p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)
        data["paired"] = dict(wins=wins, losses=losses, tied=n-discordant, delta_pp=round(sum(diffs)*100/n, 2),
                              bootstrap_95_pp=[boot[249], boot[9749]], exact_mcnemar_p=round(p, 5))
        def tokens(row):
            agent = row["usage"]["agent"]
            return agent["prompt_tokens"] + agent["completion_tokens"]
        totals = {arm: sum(tokens(pair[arm]) for pair in pairs.values()) for arm in arms}
        data["paired"]["agent_tokens_saved_pct"] = round(100 * (1 - totals[right] / totals[left]), 2)
        data["paired"]["lower_token_pairs"] = sum(tokens(p[right]) < tokens(p[left])
                                                   for p in pairs.values())
        if "echorail" in arms:
            data["echorail"]["repeated_clarification_cases"] = sum(
                p["echorail"]["gate"].get("refused", 0) > 1 for p in pairs.values())
    return summary


def archive(path):
    return [json.loads(s) for s in path.read_text("utf-8").splitlines()]


def compare(rows, *, partial=False):
    old = archive(ARCHIVE)
    populations = validate(old)
    observed = {(r["language"], r["task"]) for r in rows}
    check(all(r["arm"] == V2 for r in rows), "expected v2 only")
    check(all(lang in populations and task in populations[lang] for lang, task in observed),
          "unexpected v2 task")
    if not partial:
        check(len(observed) == sum(SIZES.values()), "incomplete v2 population, use --partial to inspect")
    if partial:
        old = [r for r in old if (r["language"], r["task"]) in observed]
    validate(old + rows, (*ARMS, V2), subset=partial)
    result = {arm: summarize([r for r in old if r["arm"] == arm] + rows, (arm, V2), subset=partial)
              for arm in ARMS}
    for lang, pairs in populations.items():
        missing = sorted(t for t in pairs if (lang, t) not in observed)
        for arm in ARMS:
            data = result[arm][lang]
            data["missing"] = missing
            if missing:
                data["scope"] = "incomplete: observed pairs only"
                data["paired"].pop("exact_mcnemar_p")
                data["paired"].pop("bootstrap_95_pp")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--v2", action="store_true", help="Compare a full v2 run to both frozen arms.")
    parser.add_argument("--partial", action="store_true", help="Explicitly permit incomplete v2 pairs.")
    args = parser.parse_args()
    if args.export and not args.work:
        parser.error("--export requires --work")
    rows = collect(args.work) if args.work else archive(V2_ARCHIVE if args.v2 else ARCHIVE)
    if args.partial and not args.v2:
        parser.error("--partial is only for a v2 run compared to the full archive")
    report = compare(rows, partial=args.partial) if args.v2 else summarize(rows)
    if args.export:
        with args.export.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Paired official τ² Retail text rollouts. No remote call without --allow-paid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Event
import traceback
from unittest.mock import patch

from evaluation.rail_tau_gateway import RetailGateway
from evaluation.rail_tau_v2 import RetailGatewayV2
from evaluation.rail_tau_transport import CURRENT, Meter, TransportError, completion, REMOTE_MODEL

REVISION = "c93a1616fa14a7a9fb1a4ff61bb426ba116b4199"
ARMS = ("plain", "echorail")
V2 = "echorail_v2"
STEPS = 60
SEED = 42
UPSTREAM = "8d1f692f94ea459cb38bb1af4dca65223df76a38ff100b93d78a95efb0947778"


def upstream_digest(src, data):
    """Pin the upstream Python package and Retail inputs, normalizing git CRLF."""
    import hashlib
    h = hashlib.sha256()
    inputs = ("domains/retail/db.json", "domains/retail/policy.md", "domains/retail/tasks.json",
              "domains/retail/split_tasks.json", "multilingual/en/pack.yaml", "multilingual/zh/pack.yaml",
              "multilingual/en/retail_metadata_en.json", "multilingual/en/retail_tasks_en.json",
              "multilingual/zh/retail_metadata_zh.json", "multilingual/zh/localization/retail.json",
              "multilingual/zh/regional/retail.json")
    sources = sorted(p.relative_to(src).as_posix() for p in src.rglob("*.py"))
    for root, paths in ((src, sources), (data, inputs)):
        for path in paths:
            content = (root / path).read_bytes().replace(b"\r\n", b"\n")
            h.update(path.encode() + b"\0" + hashlib.sha256(content).digest())
    return h.hexdigest()


def comparable(row):
    copy = json.loads(json.dumps(row))
    for stats in copy["usage"].values():
        stats.pop("attempts", None)
    return copy


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def population(lang):
    from tau2.runner.helpers import select_run_tasks
    from tau2.multilingual.runtime import pin_language_artifacts
    from tau2.data_model.simulation import TextRunConfig
    cfg = TextRunConfig(domain="retail", language=lang, agent="llm_agent",
                        user="user_simulator", task_split_name="test" if lang == "en" else None,
                        llm_agent="deepseek/agent", llm_user="deepseek/user",
                        max_steps=STEPS, seed=SEED, num_trials=1)
    tasks = select_run_tasks(cfg, pin_language_artifacts(cfg))
    if len(tasks) != {"en": 40, "zh": 50}[lang] or len(set(t.id for t in tasks)) != len(tasks):
        raise ValueError("unexpected task population")
    if any({b.value for b in t.evaluation_criteria.reward_basis} - {"DB", "NL_ASSERTION"} for t in tasks):
        raise ValueError("unexpected reward basis")
    return cfg, tasks


def run(job):
    from tau2.run import build_orchestrator, run_simulation
    from tau2.multilingual.runtime import task_digest
    args, config, task, arm = job
    language = config.language
    folder = args.work / language / task.id / arm
    if args.allow_paid:
        folder.mkdir(parents=True, exist_ok=True)
    prefix = args.reuse_prefix / language / task.id / arm if args.reuse_prefix else None
    meter = Meter(folder, args.allow_paid, prefix=prefix)
    tag = CURRENT.set(meter)
    meta = dict(language=language, arm=arm, task=task.id, task_sha=task_digest(task),
                seed=SEED, revision=REVISION, model=REMOTE_MODEL, max_steps=STEPS)
    try:
        existing = folder / "result.json"
        if existing.exists() and args.allow_paid:
            prior = json.loads(existing.read_bytes())
            if any(prior[key] != value for key, value in meta.items()):
                raise ValueError("configuration mismatch")
            return True
        if args.billing_blocked.is_set():
            return False
        orch = build_orchestrator(config.model_copy(deep=True), task.model_copy(deep=True), seed=SEED)
        with tempfile.TemporaryDirectory() as temp:
            gateway = {"plain": None, "echorail": RetailGateway, V2: RetailGatewayV2}[arm]
            gate = gateway(orch, Path(temp), language) if gateway else None
            sim = run_simulation(orch)
        reward = sim.reward_info
        if args.allow_paid:
            save(folder / "simulation.json", sim.model_dump(mode="json"))
        checks = reward.nl_assertions or []
        expected = task.evaluation_criteria.nl_assertions or []
        breakdown = {k.value: v for k, v in (reward.reward_breakdown or {}).items()}
        if "NL_ASSERTION" in breakdown and len(checks) != len(expected):
            raise ValueError("judge assertion count mismatch")
        tools = [c.name for m in sim.messages if m.role == "assistant" for c in m.tool_calls or []]
        users = [m.content or "" for m in sim.messages if m.role == "user"]
        assistants = [m.content for m in sim.messages if m.role == "assistant" and m.content]
        def han(lines):
            return sum(bool(re.search(r"[\u3400-\u9fff]", s)) for s in lines)
        row = dict(**meta, reward=reward.reward, breakdown=breakdown, assertions=len(checks),
                   end=sim.termination_reason.value, tools=tools,
                   tool_errors=sum(bool(m.error) for m in sim.messages if m.role == "tool"),
                   user_utterances=len(users), agent_utterances=len(assistants),
                   user_han=han(users), agent_han=han(assistants),
                   gate=dict(gate.stats) if gate else {}, usage=meter.usage)
        if args.allow_paid:
            save(existing, row)
        elif comparable(row) != comparable(json.loads(existing.read_bytes())):
            raise ValueError("offline score or trajectory mismatch")
        print(language, task.id, arm, row["end"], reward.reward, "tools", len(tools),
              "responses", meter.sequence, flush=True)
        return True
    except Exception as exc:
        frames = [(Path(f.filename).name, f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)]
        reason = str(exc) if isinstance(exc, TransportError) else type(exc).__name__
        if reason == "http_402":
            args.billing_blocked.set()
        if args.allow_paid:
            save(folder / "error.json", dict(**meta, reason=reason, frames=frames, usage=meter.usage))
        print(language, task.id, arm, reason, frames[-4:], flush=True)
        return False
    finally:
        CURRENT.reset(tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--scored-only", action="store_true", help="Replay completed rows only, offline.")
    parser.add_argument("--v2-only", action="store_true",
                        help="Run only the revised gateway in a separate cache namespace.")
    parser.add_argument("--reuse-prefix", type=Path,
                        help="Optional earlier v2 work directory. Reuse only identical request prefixes.")
    parser.add_argument("--language", choices=("en", "zh", "both"), default="both")
    parser.add_argument("--limit", type=int, choices=range(1, 51), default=1)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    args = parser.parse_args()
    args.billing_blocked = Event()
    if args.scored_only and args.allow_paid:
        parser.error("--scored-only is an offline verification mode")
    if args.reuse_prefix and (not args.v2_only or not args.allow_paid or args.reuse_prefix.resolve() == args.work.resolve()):
        parser.error("--reuse-prefix requires a separate source, --v2-only and --allow-paid")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    from loguru import logger
    logger.remove()
    from tau2.evaluator import evaluator_nl_assertions as nl
    from tau2.utils import llm_utils
    from tau2.utils.utils import DATA_DIR
    if upstream_digest(Path(llm_utils.__file__).resolve().parents[1], DATA_DIR / "tau2") != UPSTREAM:
        raise ValueError(f"Expected τ² source and data at {REVISION}")
    jobs = []
    for lang in (("en", "zh") if args.language == "both" else [args.language]):
        cfg, tasks = population(lang)
        for i, task in enumerate(tasks[:args.limit]):
            arms = (V2,) if args.v2_only else (ARMS if i % 2 == 0 else ARMS[::-1])
            jobs.extend((args, cfg, task, arm) for arm in arms)
    if args.scored_only:
        total = len(jobs)
        jobs = [job for job in jobs if (args.work / job[1].language / job[2].id / job[3] / "result.json").is_file()]
        print(f"Replaying {len(jobs)}/{total} available rows.")
        if not jobs:
            parser.error("no completed rows to verify")
    with ExitStack() as scope:
        scope.enter_context(patch.object(llm_utils, "completion", completion))
        scope.enter_context(patch.object(nl, "DEFAULT_LLM_NL_ASSERTIONS", "deepseek/judge"))
        scope.enter_context(patch.object(nl, "DEFAULT_LLM_NL_ASSERTIONS_ARGS", {}))
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(run, jobs))
    print(f"Scored {sum(results)}/{len(results)}", flush=True)
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

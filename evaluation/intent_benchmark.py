"""Compare LLM-only and existing intent fusion using identical local model responses."""

import argparse
import asyncio
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx

from core.intent_recognizer import IntentCategory, IntentRecognizer
from evaluation.evaluator import IntentEvaluator, IntentTestCase


ROOT = Path(__file__).parent
LABELS = [item.value for item in IntentCategory]
SAMPLING = {"temperature": 0, "seed": 42, "max_tokens": 160}
WILSON_Z = NormalDist().inv_cdf(0.975)
SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": LABELS},
        "confidence": {"type": "number"},
        "reasoning": {"type": "string"},
    },
    "required": ["intent", "confidence", "reasoning"],
    "additionalProperties": False,
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def accuracy_summary(correct, total):
    rate = correct / total if total else 0.0
    interval = None
    if total:
        z_squared = WILSON_Z ** 2
        denominator = 1 + z_squared / total
        center = (rate + z_squared / (2 * total)) / denominator
        radius = WILSON_Z * sqrt(rate * (1 - rate) / total + z_squared / (4 * total ** 2)) / denominator
        interval = [round(center - radius, 4), round(center + radius, 4)]
    return {"correct": correct, "accuracy": round(rate, 4), "wilson_95_ci": interval}


class ReplayRecognizer(IntentRecognizer):
    def __init__(self, predictions, *, llm_only=False):
        super().__init__(api_key="offline-only")
        self.client = None
        self.predictions = predictions
        self.llm_only = llm_only

    async def _llm_recognize(self, message, history):
        prediction = self.predictions[message]
        return {**prediction, "intent": IntentCategory(prediction["intent"])}

    async def recognize(self, message, history=None):
        if self.llm_only:
            return SimpleNamespace(reasoning="", **await self._llm_recognize(message, history))
        return await super().recognize(message, history)


async def capture(cases, url, model, model_sha256=None, model_revision=None, engine=None):
    target = urlsplit(url)
    if (target.scheme != "http" or target.hostname not in {"127.0.0.1", "::1"}
            or target.username or target.password or target.query or target.fragment):
        raise ValueError("Pass a local HTTP endpoint at 127.0.0.1 or [::1].")

    async with httpx.AsyncClient(timeout=120, trust_env=False) as local:
        async def complete(**request):
            response = await local.post(url, json={
                "model": model,
                "messages": request["messages"],
                **SAMPLING,
                "response_format": {"type": "json_schema", "json_schema": {"name": "intent", "strict": True, "schema": SCHEMA}},
            })
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("Local model did not finish the intent response.")
            return SimpleNamespace(content=[choice["message"]["content"]])

        recognizer = IntentRecognizer(api_key="offline-only", model=model)
        recognizer.client = SimpleNamespace(messages=SimpleNamespace(create=complete))
        predictions = {}
        for item in cases:
            parsed = await recognizer._llm_recognize(item["message"], None)
            confidence = parsed.get("confidence")
            if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
                raise ValueError(f"Invalid model confidence on {item['id']}")
            if parsed.get("failed"):
                raise RuntimeError(f"Local inference or parsing failed on {item['id']}.")
            predictions[item["id"]] = {"intent": parsed["intent"].value, "confidence": confidence}

    return {
        "model": model, "model_sha256": model_sha256, "model_revision": model_revision,
        "inference_engine": engine, "sampling": SAMPLING, "dataset_sha256": digest(cases),
        "predictions": predictions,
    }


async def evaluate(cases, captured):
    ids = {item["id"] for item in cases}
    predictions = captured["predictions"]
    if set(predictions) != ids or captured["dataset_sha256"] != digest(cases):
        raise ValueError("Predictions must match the pinned dataset.")
    keyed = {item["message"]: predictions[item["id"]] for item in cases}
    tests = [IntentTestCase(item["message"], item["expected_intent"]) for item in cases]
    llm = await IntentEvaluator(ReplayRecognizer(keyed, llm_only=True)).evaluate(tests)
    fusion = await IntentEvaluator(ReplayRecognizer(keyed)).evaluate(tests)
    paired = []
    for item, baseline, candidate in zip(cases, llm["cases"], fusion["cases"]):
        paired.append({
            "id": item["id"], "expected": item["expected_intent"],
            "llm_only": baseline["predicted"], "fusion": candidate["predicted"],
        })
    groups = {}
    for prefix in ("F", "N"):
        rows = [row for row in paired if row["id"].startswith(prefix)]
        groups[prefix] = {
            "total": len(rows),
            **{method: accuracy_summary(sum(row[method] == row["expected"] for row in rows), len(rows))
               for method in ("llm_only", "fusion")},
        }
    fixed = [row["id"] for row in paired if row["llm_only"] != row["expected"] == row["fusion"]]
    broke = [row["id"] for row in paired if row["llm_only"] == row["expected"] != row["fusion"]]
    return {
        "model": captured["model"],
        "dataset_sha256": captured["dataset_sha256"],
        "total": len(cases),
        "llm_only": {**accuracy_summary(llm["correct"], len(cases)), "macro_f1": llm["macro_f1"]},
        "fusion": {**accuracy_summary(fusion["correct"], len(cases)), "macro_f1": fusion["macro_f1"]},
        "groups": groups,
        "paired_correctness_disagreements": {"fusion_only_correct": len(fixed), "llm_only_correct": len(broke)},
        "fusion_fixed": fixed,
        "fusion_broke": broke,
        "cases": paired,
    }


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-url", help="Local OpenAI-compatible chat completion endpoint")
    parser.add_argument("--model", help="Local model served at --capture-url")
    parser.add_argument("--model-sha256", help="SHA-256 of the model file used for capture")
    parser.add_argument("--model-revision", help="Optional source revision of the model file")
    parser.add_argument("--engine", help="Optional local inference engine and version")
    parser.add_argument("--predictions", type=Path, help="Read captured predictions, or write new predictions during capture")
    parser.add_argument("--output", type=Path, help="Optional per-case report file")
    options = parser.parse_args()
    cases = json.loads((ROOT / "intent_cases.json").read_text(encoding="utf-8"))["cases"]
    if (not 50 <= len(cases) <= 100 or len({item["id"] for item in cases}) != len(cases)
            or len({item["message"] for item in cases}) != len(cases)
            or any(item["expected_intent"] not in LABELS for item in cases)):
        raise ValueError("Dataset must contain 50–100 unique labeled messages.")

    if options.capture_url:
        if not options.model or not options.predictions:
            parser.error("--capture-url requires --model and a new --predictions path")
        if options.predictions.exists():
            parser.error("Choose a new destination for captured predictions.")
        captured = await capture(
            cases, options.capture_url, options.model, options.model_sha256, options.model_revision, options.engine,
        )
        write_json(options.predictions, captured)
    else:
        source = options.predictions or ROOT / "intent_predictions.json"
        captured = json.loads(source.read_text(encoding="utf-8"))

    report = await evaluate(cases, captured)
    if options.output:
        write_json(options.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

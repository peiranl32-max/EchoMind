import asyncio
import json
from types import SimpleNamespace

import pytest

from evaluation import hospital_eval, hospital_review
from workflows.hospital_navigation import get_guide


@pytest.fixture
def reports(tmp_path, monkeypatch):
    fixture = [
        {"id": case, "steps": [{"op": "chat", "message": "模拟预约怎么退号？", "guides": ["cancel"]}]}
        for case in ("P01", "P02", "P03")
    ]
    monkeypatch.setattr(hospital_review, "read_suite", lambda _: (fixture, "a" * 64, 3))

    def write(name, states=(True, True, True), **changed_start):
        start = {
            "event": "start", "suite": "holdout", "revision": "v1", "fixture_sha256": "a" * 64,
            "cases": 3, "fixture_chat_turns": 3, "require_stack": True,
            "health": {"simulation": True, "mode": "integrated"},
            **changed_start,
        }
        rows = [start]
        passed, failed = [], []
        for case, state in zip(fixture, states, strict=True):
            case_id = case["id"]
            step = case["steps"][0]
            guide = get_guide("cancel")
            rows.extend([
                {"event": "request", "case": case_id, "step": 1, "op": "chat",
                 "input": step["message"], "expected": step},
                {"event": "result", "case": case_id, "step": 1, "op": "chat", "status": 200,
                 "evidence": {"message": guide["text"], "response_complete": True, "truncated": False,
                              "citations": [{key: guide[key] for key in ("id", "title", "text")}],
                              "session_id": "DO-NOT-SEND"}},
                {"event": "case_complete", "case": case_id, "passed": state},
            ])
            (passed if state else failed).append(case_id)
        rows.append({"event": "summary", "passed": passed, "failed": failed, "unverified": [], "stopped": None})
        path = tmp_path / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    return write


def test_holdout_is_separate_from_fixed_cases_and_budget():
    fixed, fixed_digest, _ = hospital_eval.read_suite("fixed")
    holdout, holdout_digest, queries = hospital_eval.read_suite("holdout")
    assert len(fixed) == 20 and queries == len(holdout) == 8
    assert fixed_digest != holdout_digest
    assert not ({case["id"] for case in fixed} & {case["id"] for case in holdout})
    assert sum(hospital_eval.step_budget(step) for case in holdout for step in case["steps"]) == 6


def test_compare_saved_outcomes_and_never_overwrite_baseline(reports, tmp_path):
    previous = reports("prior.jsonl", states=(False, True, True), revision=None)
    baseline = tmp_path / "baseline.json"
    frozen = hospital_review.freeze(previous, baseline, legacy_revision="previous")
    assert frozen["revision"] == "previous"
    before = baseline.read_bytes()
    with pytest.raises(FileExistsError):
        hospital_review.freeze(previous, baseline, legacy_revision="previous")
    candidate = reports("candidate.jsonl", states=(True, False, True), revision="candidate")
    result = hospital_review.compare(baseline, candidate)
    assert result["baseline_revision"] == "previous"
    assert result["candidate_revision"] == "candidate"
    assert result["improved"] == ["P01"]
    assert result["regressed"] == ["P02"]
    assert result["stable_pass"] == ["P03"]
    assert baseline.read_bytes() == before


@pytest.mark.parametrize("change", [
    {"fixture_sha256": "b" * 64},
    {"revision": "bad revision with spaces"},
    {"health": {"simulation": True, "mode": "integrated", "chat_provider": "deepseek"}},
    {"require_stack": False},
])
def test_compare_rejects_incompatible_evidence(reports, tmp_path, change):
    baseline = tmp_path / "baseline.json"
    hospital_review.freeze(reports("prior.jsonl"), baseline)
    with pytest.raises(ValueError):
        hospital_review.compare(baseline, reports("bad.jsonl", **change))


def test_compare_rejects_stopped_summary_and_malformed_baseline(reports, tmp_path):
    candidate = reports("candidate.jsonl")
    mismatched = tmp_path / "baseline.json"
    payload = hospital_review.freeze(candidate, mismatched)
    del payload["outcomes"]["P02"]
    mismatched.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="one completed outcome"):
        hospital_review.compare(mismatched, candidate)

    rows = [json.loads(line) for line in candidate.read_text(encoding="utf-8").splitlines()]
    rows[-1]["stopped"] = {"case": "P03"}
    candidate.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="interrupted"):
        hospital_review.freeze(candidate, tmp_path / "new.json")


def test_judge_scores_complete_reply_records_invalid_and_respects_budget(reports, tmp_path):
    saved = reports("run.jsonl")
    output = tmp_path / "judge.jsonl"
    supplied = []

    async def create(**kwargs):
        payload = kwargs["messages"][0]["content"]
        assert "DO-NOT-SEND" not in payload
        assert json.loads(payload)["citations"][0]["id"] == "cancel"
        supplied.append(payload)
        text = '{"relevance": 1, "accuracy": 1, "completeness": 0.5, "helpfulness": 0.8}'
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn" if len(supplied) == 1 else "max_tokens",
            usage=SimpleNamespace(input_tokens=90, output_tokens=12),
        )

    sdk = SimpleNamespace(messages=SimpleNamespace(create=create))
    assert asyncio.run(hospital_review.judge(sdk, saved, output, max_calls=2)) == {
        "attempted": 2, "scored": 1, "provider_failed": False,
    }
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["status"] for row in rows[1:-1]] == ["scored", "invalid_response", "budget_skipped"]
    assert rows[1]["scores"]["accuracy"] == 1
    assert rows[2]["stop_reason"] == "max_tokens"
    assert rows[2]["usage"] == {"input_tokens": 90, "output_tokens": 12}
    with pytest.raises(FileExistsError):
        asyncio.run(hospital_review.judge(sdk, saved, output, max_calls=2))
    assert len(supplied) == 2


def test_judge_validation_refuses_bad_scores_and_unverified_sources(reports, tmp_path):
    duplicate = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(
        type="text", text='{"relevance": 0, "relevance": 1, "accuracy": 1, "completeness": 1, "helpfulness": 1}',
    )])
    with pytest.raises(ValueError, match="Duplicate"):
        hospital_review._scores(duplicate)
    invalid = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(
        type="text", text='{"relevance": true, "accuracy": 1, "completeness": 1, "helpfulness": 1}',
    )])
    with pytest.raises(ValueError, match="Invalid"):
        hospital_review._scores(invalid)

    saved = reports("run.jsonl")
    rows = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()]
    rows[2]["evidence"]["citations"][0]["text"] = "DO-NOT-SEND"
    saved.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    async def unexpected(**_):
        pytest.fail("Unverified evidence must be blocked before sending any Judge request.")

    sdk = SimpleNamespace(messages=SimpleNamespace(create=unexpected))
    with pytest.raises(ValueError, match="synthetic guide"):
        asyncio.run(hospital_review.judge(sdk, saved, tmp_path / "judge.jsonl", max_calls=2))

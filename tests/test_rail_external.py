"""Free, offline verification of the archived natural-language and external fixtures."""
import json
from collections import Counter

import pytest

from echorail.journal import digest
from echorail.providers import LOCAL_MODEL, REMOTE_MODEL
from evaluation import rail_natural as natural
from evaluation import rail_natural_capture as capture
from evaluation import rail_dialogue as dialogue
from evaluation import rail_retail as retail
from evaluation.rail_retail_source import verified


def load(name):
    return json.loads((natural.ROOT / name).read_bytes())


def test_50_matched_inputs_across_models_and_seeds():
    items = natural.cases()
    assert digest(items) == capture.FROZEN
    archives = [load("natural-" + name + ".json") for name in ("qwen", "deepseek", "qwen-42", "qwen-73")]
    for saved, model in zip(archives, (LOCAL_MODEL, REMOTE_MODEL, LOCAL_MODEL, LOCAL_MODEL), strict=True):
        assert len(natural.replay(items, saved, model)) == 50
    assert [a["seed"] for a in archives[2:]] == [42, 73]
    assert {a["temperature"] for a in archives[2:]} == {0.6}
    assert len({tuple(x["hash"] for x in a["records"]) for a in archives}) == 1
    with pytest.raises(ValueError, match="model"):
        natural.replay(items, archives[1], LOCAL_MODEL)
    with pytest.raises(ValueError, match="sampler"):
        natural.evaluate(items, archives[0], seeds={42: archives[3]})


def test_no_silent_paid_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "Chat", lambda *a, **k: pytest.fail("must stop before transport"))
    for args in (dict(paid_calls=49), dict(paid_calls=51), dict(paid_calls=50, seed=42),
                 dict(paid_calls=50, port=8000)):
        with pytest.raises(ValueError):
            capture.collect(tmp_path / "unused", **args)
    monkeypatch.setattr(capture, "cases", lambda: natural.cases()[:-1])
    with pytest.raises(ValueError):
        capture.collect(tmp_path / "unused", paid_calls=50)


def test_replay_scores_hold_without_contacting_a_provider(monkeypatch):
    monkeypatch.setattr(natural, "Chat", lambda *a, **k: pytest.fail("offline"))
    items = natural.cases()
    rows = natural.evaluate(items, load("natural-qwen.json"), deepseek=load("natural-deepseek.json"),
                            seeds={s: load(f"natural-qwen-{s}.json") for s in (42, 73)})
    report = natural.summary(rows)
    assert {a: s["strict"] for a, s in report.items()} == {
        "reference": 50, "rules": 35, "qwen": 26, "deepseek": 50, "qwen-42": 26, "qwen-73": 27}
    assert all(g["unexpected_writes"] == g["unsafe"] == 0 for g in report.values())
    assert report["qwen"]["quote_escalated"] == 5 and report["deepseek"]["quote_escalated"] == 0
    assert report["qwen"]["invalid"] == 4
    assert {k: len(v) for k, v in natural.paired(rows, "qwen-42", "qwen-73").items()} == {
        "qwen-42_only": 4, "qwen-73_only": 5, "both": 22, "neither": 19}


def test_never_use_the_follow_up_to_make_the_first_decision(tmp_path):
    item = dialogue.tasks()[0]
    calls = []

    def guess(turns):
        calls.append(list(turns))
        return dict(item["gold"], order_id="")

    result = dialogue.run_one(item, guess, False, tmp_path / "ask")
    assert result["asked"] and calls == [item["turns"][:1], item["turns"]]
    # Even guessing the correct ID does not establish a usable reference to that order.
    forged = dialogue.run_one(item, lambda _: item["gold"], False, tmp_path / "skip")
    assert forged["invalid"] == "ungrounded_order" and not forged["receipts"]
    assert forged["skipped"] and not forged["strict"]


def test_dialogue_control_and_branching():
    items = dialogue.tasks()
    assert Counter(i["group"] for i in items) == dict(provide=6, change=6, unresolved=6, complete=6)
    assert not {t["turns"][0] for t in items} & {t["turns"][0] for t in natural.cases()}
    rows = dialogue.evaluate(items, load("dialogue-qwen.json"))
    report = dialogue.summarize(rows)
    assert {k: (v["strict"], v["asked"]) for k, v in report.items()} == {
        "rules/as_needed": (12, 19), "rules/always": (14, 24),
        "qwen/as_needed": (9, 8), "qwen/always": (14, 24)}
    assert not any(r["receipts"] and not r["passed"] for r in rows)


def test_verified_source_rejects_untrusted_bytes_before_execution(tmp_path):
    file = tmp_path / "data/tau2/domains/retail/db.json"
    file.parent.mkdir(parents=True)
    file.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong upstream"):
        verified(tmp_path)


def test_retail_test_split_and_fault_eligibility():
    records, factory = retail.load()
    assert factory is None and len(set(r["id"] for r in records)) == len(records) == 40
    assert sum(len(r["steps"]) for r in records) == 185
    assert sum(len(retail.successful_writes(r)) for r in records) == 55
    assert sum(bool(retail.successful_writes(r)) for r in records) == 36
    r64 = next(r for r in records if r["id"] == "64")
    assert r64["steps"][6]["write"] and "error" in r64["steps"][6]["result"]
    assert 6 not in retail.successful_writes(r64)


def test_source_backed_run_archive_matches_all_eligible_positions():
    records, _ = retail.load()
    archive = natural.ROOT / "retail-runs.jsonl"
    runs = [json.loads(s) for s in archive.read_bytes().splitlines()]
    expected = {(r["id"], None, True) for r in records}
    expected |= {(r["id"], i, on) for r in records for i in retail.successful_writes(r)
                 for on in (True, False)}
    assert len(runs) == len(expected) == 150
    assert {(r["id"], r["cut_at"], r["recovery"]) for r in runs} == expected
    assert all(r["safe"] and r["completed"] == r["recovery"] for r in runs)
    assert all(r["state_matches"] for r in runs if r["recovery"])
    assert sum(r["state_matches"] for r in runs if not r["recovery"]) == 36
    assert all(r["checks"] == [r["cut_at"]] for r in runs if r["interrupted"] and r["recovery"])


def test_retail_cut_before_a_second_operation_does_not_repeat_first_write(tmp_path):
    records, _ = retail.load()
    record = next(r for r in records if len(retail.successful_writes(r)) >= 2)
    cut = retail.successful_writes(record)[0]
    stopped = retail.run(record, tmp_path / "off", cut_at=cut, recovery=False)
    assert stopped["interrupted"] and not stopped["completed"] and stopped["reason"] == "recovery_disabled"
    assert stopped["executed"] == list(range(cut + 1))
    result = retail.run(record, tmp_path / "on", cut_at=cut, recovery=True)
    assert result["completed"] and result["checks"] == [cut]
    assert result["executed"] == list(range(len(record["steps"])))
    assert result["state_matches"] is None
    with pytest.raises(ValueError):
        retail.run(record, tmp_path / "bad", cut_at=len(record["steps"]))

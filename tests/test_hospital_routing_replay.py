import asyncio
import json

from evaluation.routing_policy.hospital import open_hospital_journal, replay
from workflows.hospital_agents import HospitalAgents


def test_reopens_and_replays_hospital_routing_without_request_content(monkeypatch, tmp_path):
    monkeypatch.setenv("ECHOMIND_HOSPITAL_ROUTING_LOG_DIR", str(tmp_path))
    first = HospitalAgents(routing_journal=open_hospital_journal())
    first.route_role_scores = lambda: {"navigation": 0.6, "availability": 0.1}
    second = HospitalAgents(routing_journal=open_hospital_journal())

    actual = asyncio.run(first.run("navigation", question="请介绍一下"))
    asyncio.run(second.run("availability", message="private marker never logged",
                           question="private question never logged", supporting_intents=("cancel",)))

    path = tmp_path / "events.jsonl"
    raw = path.read_text(encoding="utf-8")
    events = [json.loads(line) for line in raw.splitlines()]
    assert "never logged" not in raw and "请介绍一下" not in raw
    assert events[0]["request_id"] == actual["trace"][0]["request_id"]
    assert events[0]["selected"]["primary"] == "availability"
    assert events[1]["selected"]["supporting"] == ["booking"]
    assert replay(path) == {"matched": 2, "changed": 0, "invalid_rows": 0, "changes": []}
    assert replay(path, threshold=0.8)["changes"] == [{
        "request_id": events[0]["request_id"], "replayed": {"primary": "navigation", "supporting": [], "confidence": 0.4},
    }]
    with path.open("a", encoding="utf-8") as file:
        file.write('{"kind":')
    assert replay(path)["invalid_rows"] == 1


def test_hospital_route_stays_available_when_journal_write_fails(tmp_path):
    class BrokenJournal:
        code_hash = "fake"
        failures = 0

        def append(self, event):
            raise OSError("unavailable")

        def failed(self):
            self.failures += 1

    journal = BrokenJournal()
    result = asyncio.run(HospitalAgents(routing_journal=journal).run("cancel", question="怎么取消预约？"))
    assert journal.failures == 1
    assert result["agent"] == "booking" and [item["id"] for item in result["citations"]] == ["cancel"]

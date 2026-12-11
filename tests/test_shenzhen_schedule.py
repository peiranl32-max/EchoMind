import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from workflows.shenzhen_schedule import BOOKING_URL, PublicSchedule


@pytest.fixture
def schedule_snapshot():
    """Synthetic records in the hospital's response format."""
    return (Path(__file__).parent / "fixtures" / "shenzhen_schedule_snapshot.json").read_bytes()


def test_public_schedule_filters_and_keeps_only_published_display_fields(monkeypatch, schedule_snapshot):
    requests = []

    def replay(request):
        requests.append(request)
        return httpx.Response(200, content=schedule_snapshot)

    instant = datetime(2026, 12, 10, 17, tzinfo=timezone.utc)
    with httpx.Client(transport=httpx.MockTransport(replay)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        service = PublicSchedule(now=lambda: instant)
        result = service.search("口腔科", day=date(2026, 12, 11))
        assert result["rows"] == [{
            "date": "2026-12-11", "doctor": "示例医师甲", "campus": "示例东院区",
            "department": "口腔科门诊", "period": "上午 下午", "title": "医师",
        }]
        result["rows"][0]["doctor"] = "编辑值"
        cached = service.search("口腔科")
    assert result["status"] == "ok"
    assert result["date_from"] == "2026-12-11"
    assert result["date_to"] == "2026-12-18"
    assert result["fetched_at"] == "2026-12-11T01:00:00+08:00"
    assert result["published_at"] is None
    assert result["booking_url"] == BOOKING_URL
    assert "ks=%E5%8F%A3%E8%85%94%E7%A7%91" in result["source_url"]
    assert len(cached["rows"]) == 2
    assert cached["rows"][0]["doctor"] == "示例医师甲"
    assert cached["rows"][1]["title"] == ""
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://www.szszyy.cn/Ajax/AjaxData.aspx"
    assert request.headers["user-agent"] == "EchoMind/0.1 (+https://github.com/peiranl32-max/EchoMind)"
    assert parse_qs(request.content.decode("ascii"), keep_blank_values=True) == {
        "action": ["GetSchedule"], "ks": ["口腔科"], "ys": [""],
    }


def test_provider_failure_keeps_only_same_recently_fetched_query_with_its_original_time(schedule_snapshot):
    instant = datetime(2026, 12, 11, 15, 55, tzinfo=timezone.utc)
    started = instant
    available = True

    def fetch(department, doctor):
        if not available:
            raise httpx.ConnectError("upstream unavailable")
        return json.loads(schedule_snapshot)

    service = PublicSchedule(fetch=fetch, now=lambda: instant, clock=lambda: (instant - started).total_seconds())
    fresh = service.search("口腔科")
    available = False
    instant += timedelta(minutes=6)
    stale = service.search("口腔科")
    assert stale["status"] == "stale"
    assert stale["fetched_at"] == fresh["fetched_at"]
    assert [record["date"] for record in stale["rows"]] == ["2026-12-12"]
    assert service.search("针灸科")["status"] == "rate_limited"
    instant += timedelta(minutes=20)
    missing = service.search("口腔科")
    assert missing["status"] == "unavailable"
    assert missing["fetched_at"] is None and missing["rows"] == []


def test_limiter_covers_all_queries_with_same_query_cache_and_reopens(schedule_snapshot):
    started = datetime(2026, 12, 11, 2, tzinfo=timezone.utc)
    elapsed = 0
    requests = []

    def replay(department, doctor):
        requests.append((department, doctor))
        return json.loads(schedule_snapshot) if department == "口腔科" else []

    service = PublicSchedule(fetch=replay, now=lambda: started + timedelta(seconds=elapsed), clock=lambda: elapsed)
    fresh = service.search("口腔科")
    assert service.search("口腔科") == fresh
    throttled = service.search("针灸科")
    assert throttled["status"] == "rate_limited"
    assert throttled["rows"] == [] and throttled["fetched_at"] is None
    elapsed = 179
    assert service.search("针灸科")["status"] == "ok"
    elapsed = 180
    stale = service.search("口腔科")
    assert stale["status"] == "stale" and stale["fetched_at"] == fresh["fetched_at"]
    assert stale["rows"] == fresh["rows"]
    elapsed = 189
    assert service.search("口腔科")["status"] == "ok"
    assert requests == [("口腔科", ""), ("针灸科", ""), ("口腔科", "")]


def test_empty_valid_result_remains_distinct_from_upstream_protocol_error():
    assert PublicSchedule(fetch=lambda *_: []).search("无匹配")["status"] == "ok"
    assert PublicSchedule(fetch=lambda *_: {"error": True}).search("针灸科")["status"] == "unavailable"
    assert PublicSchedule(fetch=lambda *_: [{"unexpected": "data"}]).search("针灸科")["status"] == "unavailable"
    with pytest.raises(ValueError, match="至少"):
        PublicSchedule(fetch=lambda *_: []).search()

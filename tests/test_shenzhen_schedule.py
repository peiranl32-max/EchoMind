from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from workflows.shenzhen_schedule import BOOKING_URL, PublicSchedule


def row(day, name="示例医师", **extra):
    return {
        "ScheduleDate": day, "EmpName": name, "HospDesc": "福田院区",
        "LocDesc": "口腔科门诊", "TimeRange": "上午 下午", "DocTitle": "医师", **extra,
    }


def test_public_schedule_filters_and_keeps_only_published_display_fields():
    requests = []

    def fetch(department, doctor):
        requests.append((department, doctor))
        return [
            row("2026-12-10"),
            row("2026-12-11", EmpID="private-api-field", LeftAmt=5, SESSDesc="150"),
            row("2026-12-11", "已删", IsDel=True),
            row("2026-12-12", "另一位"),
        ]

    instant = datetime(2026, 12, 10, 17, tzinfo=timezone.utc)
    service = PublicSchedule(fetch=fetch, now=lambda: instant)
    result = service.search("口腔科", day=date(2026, 12, 11))
    assert result["status"] == "ok"
    assert result["date_from"] == "2026-12-11"
    assert result["date_to"] == "2026-12-18"
    assert result["fetched_at"] == "2026-12-11T01:00:00+08:00"
    assert result["published_at"] is None
    assert result["booking_url"] == BOOKING_URL
    assert "ks=%E5%8F%A3%E8%85%94%E7%A7%91" in result["source_url"]
    assert result["rows"] == [{
        "date": "2026-12-11", "doctor": "示例医师", "campus": "福田院区",
        "department": "口腔科门诊", "period": "上午 下午", "title": "医师",
    }]
    result["rows"][0]["doctor"] = "编辑值"
    assert len(service.search("口腔科")["rows"]) == 2
    assert service.search("口腔科")["rows"][0]["doctor"] == "示例医师"
    assert requests == [("口腔科", "")]


def test_provider_failure_keeps_only_same_recently_fetched_query_with_its_original_time():
    instant = datetime(2026, 12, 11, 15, 55, tzinfo=timezone.utc)
    available = True

    def fetch(department, doctor):
        if not available:
            raise httpx.ConnectError("upstream unavailable")
        return [row("2026-12-11"), row("2026-12-12")]

    service = PublicSchedule(fetch=fetch, now=lambda: instant)
    fresh = service.search("口腔科")
    available = False
    instant += timedelta(minutes=6)
    stale = service.search("口腔科")
    assert stale["status"] == "stale"
    assert stale["fetched_at"] == fresh["fetched_at"]
    assert [record["date"] for record in stale["rows"]] == ["2026-12-12"]
    assert service.search("针灸科")["status"] == "unavailable"
    instant += timedelta(minutes=20)
    missing = service.search("口腔科")
    assert missing["status"] == "unavailable"
    assert missing["fetched_at"] is None and missing["rows"] == []


def test_empty_valid_result_remains_distinct_from_upstream_protocol_error():
    assert PublicSchedule(fetch=lambda *_: []).search("无匹配")["status"] == "ok"
    assert PublicSchedule(fetch=lambda *_: {"error": True}).search("针灸科")["status"] == "unavailable"
    assert PublicSchedule(fetch=lambda *_: [{"unexpected": "data"}]).search("针灸科")["status"] == "unavailable"
    with pytest.raises(ValueError, match="至少"):
        PublicSchedule(fetch=lambda *_: []).search()

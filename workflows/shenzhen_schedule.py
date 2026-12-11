"""Read the public schedule displayed on the Shenzhen TCM Hospital website."""

import json
import re
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from threading import Lock
from time import monotonic
from urllib.parse import urlencode

import httpx


_HOSPITAL_URL = "https://www.szszyy.cn"
SOURCE_URL = f"{_HOSPITAL_URL}/VisitEnquiries/index.aspx"
BOOKING_URL = f"{_HOSPITAL_URL}/HospitalRegister/index.aspx"
_SCHEDULE_URL = f"{_HOSPITAL_URL}/Ajax/AjaxData.aspx"
_USER_AGENT = "EchoMind/0.1 (+https://github.com/peiranl32-max/EchoMind)"
_FETCH_INTERVAL_SECONDS = 10
# The official search covers today through seven days ahead in Shenzhen.
_SHENZHEN = timezone(timedelta(hours=8), "Asia/Shanghai")
_FRESH_FOR = timedelta(minutes=3)
_KEEP_FOR = timedelta(minutes=20)
_MAX_CACHE_ENTRIES = 24
_MAX_RESPONSE_BYTES = 1_000_000
_MAX_ROWS = 500
_FIELDS = {
    "EmpName": "doctor",
    "HospDesc": "campus",
    "LocDesc": "department",
    "TimeRange": "period",
    "DocTitle": "title",
}


def _keyword(value):
    clean = " ".join(value.split())
    if len(clean) > 32 or (clean and not re.fullmatch(r"[A-Za-z\u3400-\u9fff0-9·（）()\- ]+", clean)):
        raise ValueError("请输入科室或医师姓名关键词。")
    return clean


def _source_link(department, doctor):
    return f"{_HOSPITAL_URL}/VisitEnquiries/info.aspx?{urlencode({'ks': department, 'ys': doctor})}"


def _download(department, doctor):
    # This is the read-only search used by the public page, with its normal form fields.
    with httpx.stream(
        "POST", _SCHEDULE_URL,
        data={"action": "GetSchedule", "ks": department, "ys": doctor},
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT, "X-Requested-With": "XMLHttpRequest",
                 "Referer": _source_link(department, doctor)},
        timeout=5.0, follow_redirects=False,
    ) as response:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                raise ValueError("Unexpectedly large public schedule")
            body.extend(chunk)
    return json.loads(body)


def _normalize(records):
    if not isinstance(records, list):
        raise ValueError("Unexpected public schedule response")

    rows = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid public schedule row")
        if record.get("IsDel") is True:
            continue
        raw_date = record.get("ScheduleDate")
        if not isinstance(raw_date, str) or date.fromisoformat(raw_date).isoformat() != raw_date:
            raise ValueError("Invalid public schedule date")
        row = {"date": raw_date}
        for original, name in _FIELDS.items():
            value = record.get(original)
            if name == "title" and value is None:
                value = ""
            if not isinstance(value, str) or len(value) > 120 or (name != "title" and not value.strip()):
                raise ValueError("Invalid public schedule field")
            row[name] = " ".join(value.split())
        rows.append(row)
    return rows


class PublicSchedule:
    """Cache reported public records briefly and label any temporary fallback."""

    def __init__(self, *, fetch=None, now=None, clock=monotonic):
        self._fetch = fetch if fetch is not None else _download
        self._now = now if now is not None else lambda: datetime.now(_SHENZHEN)
        self._clock = clock
        self._next_fetch_at = float("-inf")
        self._cache = OrderedDict()
        self._lock = Lock()

    def search(self, department="", doctor="", day=None):
        department, doctor = _keyword(department), _keyword(doctor)
        if not (department or doctor):
            raise ValueError("请至少填写科室或医师姓名。")
        current = self._now().astimezone(_SHENZHEN)
        date_from = current.date()
        date_to = date_from + timedelta(days=7)
        if day is not None and not date_from <= day <= date_to:
            raise ValueError("官网排班仅覆盖深圳当地当天及未来 7 天。")

        key = department, doctor
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
            fresh = cached is not None and current - cached[0] < _FRESH_FOR
            allowed = False
            if not fresh:
                tick = self._clock()
                if tick >= self._next_fetch_at:
                    self._next_fetch_at = tick + _FETCH_INTERVAL_SECONDS
                    allowed = True

        if fresh:
            fetched_at, rows = cached
            status = "ok"
        elif allowed:
            try:
                rows = _normalize(self._fetch(department, doctor))
                fetched_at = self._now().astimezone(_SHENZHEN)
                status = "ok"
            except (httpx.HTTPError, ValueError):
                current = self._now().astimezone(_SHENZHEN)
                if cached is not None and current - cached[0] < _KEEP_FOR:
                    fetched_at, rows = cached
                    status = "stale"
                else:
                    fetched_at, rows, status = None, [], "unavailable"
            else:
                with self._lock:
                    self._cache[key] = fetched_at, rows
                    self._cache.move_to_end(key)
                    if len(self._cache) > _MAX_CACHE_ENTRIES:
                        self._cache.popitem(last=False)
        elif cached is not None and current - cached[0] < _KEEP_FOR:
            fetched_at, rows = cached
            status = "stale"
        else:
            fetched_at, rows, status = None, [], "rate_limited"

        query_day = day.isoformat() if day else None
        filtered = [row.copy() for row in rows
                    if date_from.isoformat() <= row["date"] <= date_to.isoformat()
                    and (query_day is None or row["date"] == query_day)]
        filtered.sort(key=lambda row: (row["date"], row["campus"], row["department"], row["doctor"]))

        return {
            "status": status,
            "rows": filtered[:_MAX_ROWS],
            "truncated": len(filtered) > _MAX_ROWS,
            "source_name": "深圳市中医院官网 · 出诊查询",
            "source_url": _source_link(department, doctor),
            "booking_url": BOOKING_URL,
            "fetched_at": fetched_at.isoformat(timespec="seconds") if fetched_at is not None else None,
            # The official search page does not specify a schedule publication time.
            "published_at": None,
            "date_from": date_from.isoformat(),
            "date_to": date_to.isoformat(),
        }

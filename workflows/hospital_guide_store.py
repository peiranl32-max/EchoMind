"""Versioned administrative supplements for the simulated hospital."""

import hashlib
import json
import re


TOPICS = frozenset({"navigation", "availability", "booking", "cancel", "reschedule", "visit"})
COLLECTION = "echomind_hospital_managed_guides_v1"
ID_PATTERN = re.compile(r"(?:navigation|availability|booking|cancel|reschedule|visit)-supplement-[a-f0-9]{24}")
NOTE_CODES = {
    "confirm_fields": ("核对预约条件", "请核对模拟院区、科室、日期和时段。"),
    "check_receipt": ("查看确认单", "请在示例医院页面查看模拟确认单和操作记录。"),
    "ask_review": ("申请模拟人工复核", "如需核对本次操作，可在页面提交模拟人工复核任务。"),
    "recheck_slots": ("重新核对号源", "请重新查询当前模拟余量，再选择可用时段。"),
    "restore_on_device": ("恢复模拟预约", "在同一浏览器可通过恢复入口查找已有的模拟预约。"),
}
MAX_NOTES = 3


def _make_record(topic, notes):
    if (topic not in TOPICS or not 1 <= len(notes) <= MAX_NOTES or any(note not in NOTE_CODES for note in notes)
            or len(notes) != len(set(notes))):
        raise ValueError("补充指南只能选择已审核的行政条目，每项最多三条。")
    payload = json.dumps({"topic": topic, "notes": notes}, separators=(",", ":"), sort_keys=True)
    revision = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    record_id = f"{topic}-supplement-{revision}"
    return payload, {
        "id": record_id,
        "version": revision,
        "title": "示例医院运营补充 · " + "、".join(NOTE_CODES[note][0] for note in notes),
        "text": "".join(NOTE_CODES[note][1] for note in notes),
        "href": f"/guides/{record_id}",
        "source": f"示例医院运营补充 {revision[:8]}（模拟）",
        "topic": topic,
    }


class HospitalGuideStore:
    def __init__(self, collection):
        self._collection = collection

    def publish(self, items):
        rows = [_make_record(item["topic"], item["notes"]) for item in items]
        if len({record["topic"] for _, record in rows}) != len(rows):
            raise ValueError("每个指南主题在同一批次中只能更新一次。")
        ids, documents = [], []
        for payload, record in rows:
            ids.extend((record["id"], f"active:{record['topic']}"))
            documents.extend((payload, payload))
        self._collection.upsert(ids=ids, documents=documents, embeddings=[[0.0]] * len(ids))
        return [record for _, record in rows]

    def _load(self, ids):
        if not ids:
            return {}
        found = self._collection.get(ids=ids, include=["documents"])
        records = {}
        for key, document in zip(found["ids"], found["documents"]):
            value = json.loads(document)
            _, record = _make_record(value["topic"], value["notes"])
            if key not in {record["id"], f"active:{record['topic']}"}:
                raise ValueError("运营指南版本校验失败。")
            records[key] = record
        return records

    def active(self, topic):
        key = f"active:{topic}"
        return self._load([key]).get(key)

    def citation(self, guide_id):
        return self._load([guide_id]).get(guide_id) if ID_PATTERN.fullmatch(guide_id) else None

    def stats(self):
        active = self._load([f"active:{topic}" for topic in sorted(TOPICS)])
        return {"active": list(active.values()), "versions": self._collection.count() - len(active),
                "simulation": True}

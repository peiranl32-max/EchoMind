"""Versioned guides and operator documents for the simulated hospital."""

import hashlib
import json
import re


TOPICS = frozenset({"navigation", "availability", "booking", "cancel", "reschedule", "visit"})
COLLECTION = "echomind_hospital_managed_guides_v1"
DOCUMENT_COLLECTION = "echomind_hospital_operator_documents_v1"
ID_PATTERN = re.compile(r"(?:navigation|availability|booking|cancel|reschedule|visit)-supplement-[a-f0-9]{24}")
DOCUMENT_ID_PATTERN = re.compile(r"hospital-doc-[a-f0-9]{64}")
NOTE_CODES = {
    "confirm_fields": ("核对预约条件", "请核对模拟院区、科室、日期和时段。"),
    "check_receipt": ("查看确认单", "请在示例医院页面查看模拟确认单和操作记录。"),
    "ask_review": ("申请模拟人工复核", "如需核对本次操作，可在页面提交模拟人工复核任务。"),
    "recheck_slots": ("重新核对号源", "请重新查询当前模拟余量，再选择可用时段。"),
    "restore_on_device": ("恢复模拟预约", "在同一浏览器可通过恢复入口查找已有的模拟预约。"),
}
MAX_NOTES = 3
MAX_DOCUMENTS = 32
MAX_DOCUMENT_LENGTH = 10_000
MAX_TITLE_LENGTH = 120
CHUNK_LENGTH = 500
_SUPPLEMENT_PREFIX = "示例医院运营补充 · "
_NOTE_BY_TITLE = {title: code for code, (title, _) in NOTE_CODES.items()}
_SENSITIVE_VALUE = re.compile(
    r"(?<![0-9])(?:1[3-9][0-9]{9}|[0-9]{17}[0-9x])(?![0-9])"
    r"|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\bsk-[a-z0-9_-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----",
    re.IGNORECASE,
)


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
        "title": _SUPPLEMENT_PREFIX + "、".join(NOTE_CODES[note][0] for note in notes),
        "text": "".join(NOTE_CODES[note][1] for note in notes),
        "href": f"/guides/{record_id}",
        "source": f"示例医院运营补充 {revision[:8]}（模拟）",
        "topic": topic,
    }


def _document_record(topic, title, text):
    if (topic not in TOPICS or not isinstance(title, str) or not isinstance(text, str)
            or not 1 <= len(title) <= MAX_TITLE_LENGTH or not 1 <= len(text) <= CHUNK_LENGTH
            or not title.strip() or not text.strip()):
        raise ValueError("无效的示例医院文档片段。")
    payload = json.dumps({"topic": topic, "title": title, "text": text}, ensure_ascii=False,
                         separators=(",", ":"), sort_keys=True)
    version = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    record_id = f"hospital-doc-{version}"
    return payload, {
        "id": record_id, "title": title, "text": text, "topic": topic, "version": version,
        "source": f"示例医院运营导入 {version[:8]}（模拟）", "href": f"/guides/{record_id}",
    }


def _chunks(text):
    while len(text) > CHUNK_LENGTH:
        # Keep whole sentences when there is a suitable boundary inside the hard limit.
        end = max(text.rfind(punctuation, CHUNK_LENGTH // 2, CHUNK_LENGTH) + 1 for punctuation in "\n。！？")
        end = end or CHUNK_LENGTH
        yield text[:end].strip()
        text = text[end:].lstrip()
    if text:
        yield text


def is_managed_guide(guide_id):
    return isinstance(guide_id, str) and bool(ID_PATTERN.fullmatch(guide_id) or DOCUMENT_ID_PATTERN.fullmatch(guide_id))


def archived_guide(reported, saved_source=None):
    """Reconstruct managed citations offline from canonical notes or a resolved document snapshot."""
    guide_id, title = reported.get("id"), reported.get("title")
    if not is_managed_guide(guide_id) or not isinstance(title, str):
        return None
    if ID_PATTERN.fullmatch(guide_id):
        if not title.startswith(_SUPPLEMENT_PREFIX):
            return None
        names = title[len(_SUPPLEMENT_PREFIX):].split("、")
        try:
            topic = guide_id.split("-")[0]
            _, record = _make_record(topic, [_NOTE_BY_TITLE[name] for name in names])
        except (KeyError, ValueError):
            return None
    else:
        if not isinstance(saved_source, dict):
            return None
        try:
            _, record = _document_record(saved_source["topic"], saved_source["title"], saved_source["text"])
        except (KeyError, TypeError, ValueError):
            return None
        if saved_source != record:
            return None
    return record if record["id"] == guide_id else None


class HospitalGuideStore:
    def __init__(self, collection, documents=None, embed=None):
        self._collection = collection
        self._documents = documents
        self._embed = embed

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
        if ID_PATTERN.fullmatch(guide_id):
            return self._load([guide_id]).get(guide_id)
        if self._documents is not None and DOCUMENT_ID_PATTERN.fullmatch(guide_id):
            found = self._documents.get(ids=[guide_id], include=["documents"])
            if found["ids"]:
                return self._read_document(guide_id, found["documents"][0])
        return None

    def import_documents(self, items):
        if self._documents is None or self._embed is None:
            raise RuntimeError("运营文档存储暂不可用。")
        if not 1 <= len(items) <= MAX_DOCUMENTS:
            raise ValueError("单批运营文档数量无效。")
        rows = {}
        for item in items:
            title, text = item["title"].strip(), item["content"].strip()
            if not 1 <= len(text) <= MAX_DOCUMENT_LENGTH or _SENSITIVE_VALUE.search(title + "\n" + text):
                raise ValueError("运营文档须使用公开演示资料，不得含个人证件、联系信息或凭据。")
            for chunk in _chunks(text):
                payload, record = _document_record(item["topic"], title, chunk)
                rows[record["id"]] = payload, record
        values = list(rows.values())
        self._documents.upsert(
            ids=list(rows), documents=[payload for payload, _ in values],
            metadatas=[{"topic": record["topic"]} for _, record in values],
            embeddings=self._embed([f"{record['title']}\n{record['text']}" for _, record in values]),
        )
        return [record for _, record in values]

    @staticmethod
    def _read_document(guide_id, document):
        value = json.loads(document)
        _, record = _document_record(value["topic"], value["title"], value["text"])
        if record["id"] != guide_id:
            raise ValueError("运营文档版本校验失败。")
        return record

    def search_documents(self, query, *, topic=None, limit=5):
        if self._documents is None or self._embed is None:
            return []
        options = {"where": {"topic": topic}} if topic is not None else {}
        found = self._documents.query(query_embeddings=self._embed([query]), n_results=limit,
                                      include=["documents", "distances"], **options)
        return [
            self._read_document(key, payload)
            for key, payload, distance in zip(found["ids"][0], found["documents"][0], found["distances"][0], strict=True)
            if distance < 0.8
        ]

    def stats(self):
        active = self._load([f"active:{topic}" for topic in sorted(TOPICS)])
        return {"active": list(active.values()), "versions": self._collection.count() - len(active),
                "documents": self._documents.count() if self._documents is not None else 0, "simulation": True}

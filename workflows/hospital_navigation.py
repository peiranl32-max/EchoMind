"""Specialist routing and cited administrative guidance for the booking demo."""

import asyncio
import hashlib
import logging
import math
import re
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic

from echomind_tools.protocol import MCPToolError
from echomind_tools.tool_manager import CircuitBreaker, CircuitState
from workflows.hospital_guide_store import COLLECTION, DOCUMENT_COLLECTION, DOCUMENT_ID_PATTERN, HospitalGuideStore


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Guide:
    title: str
    text: str
    keywords: tuple[str, ...]

    def citation(self, guide_id: str) -> dict:
        return {
            "id": guide_id,
            "title": self.title,
            "text": self.text,
            "source": "示例医院预约指南 v1（模拟）",
            "href": f"/guides/{guide_id}",
        }


_GUIDES = {
    "navigation": Guide(
        "院区与科室选择",
        "请先从演示列表选择院区、科室和日期，再查询该组合的号源。相同科室在不同院区的号源分别展示。",
        ("院区", "科室", "哪里", "东院", "西院"),
    ),
    "availability": Guide(
        "号源查询与余量",
        "号源由模拟预约服务按院区、科室和日期查询。查询结果展示当时余量，确认时会再次核验。"
        "满号时请换一个可用时段，或更换日期后重新查询。",
        ("查号", "查询号源", "号源", "余号", "余量", "有号", "满号", "时段", "可约", "改到"),
    ),
    "booking": Guide(
        "选择时段与确认",
        "选择时段后，请核对院区、科室、日期和时段，再点击确认预约。"
        "预约状态和预约编号由模拟预约服务返回。",
        ("确认", "提交", "预约成功", "已预约", "预约编号", "挂号"),
    ),
    "reschedule": Guide(
        "已确认预约改期",
        "在已确认预约的卡片点击改期，查询并选择新时段，再确认改期。新时段确认成功后，系统才释放原时段。"
        "新时段已满时，原预约继续有效，可以重新查号和选择。",
        ("改期", "改约", "更改预约"),
    ),
    "cancel": Guide(
        "取消已确认预约",
        "在已确认的预约卡片点击取消预约。模拟预约服务会更新该笔预约的状态并释放号源，"
        "结果以预约卡片更新后的状态为准。取消后可按当前余量重新选择时段。",
        ("取消", "退号", "撤销", "不去了"),
    ),
    "visit": Guide(
        "初诊与演示须知",
        "本演示使用模拟医院、模拟号源和模拟预约。通过预约确认单核对院区、科室和时段。"
        "请勿输入真实身份证号、联系方式或病历信息。",
        ("初诊", "复诊", "报到", "准备", "证件", "身份证", "医保", "材料", "须知", "病历"),
    ),
    "scope": Guide(
        "就诊导航范围",
        "请先在列表中选择科室。演示提供院区、科室与预约流程导航，科室选择由就诊人或医院专业人员决定。",
        ("挂什么科", "挂哪个科", "选哪个科", "看什么科", "看哪个科", "分诊", "症状", "诊断"),
    ),
}

_AGENT_NAMES = {
    "navigation": "navigation",
    "availability": "availability",
    "booking": "booking",
    "cancel": "booking",
    "reschedule": "booking",
}

_INFORMATIONAL = ("怎么", "如何", "流程", "规则", "条件", "可以吗", "能不能", "需要什么", "须知")
_CANCEL = ("取消", "退号", "撤销预约", "不去了")
_AVAILABILITY = ("查号", "号源", "有号", "余号", "满号", "余量", "可约", "可用时段", "预约时间", "放号")
_BOOKING = ("确认", "提交预约", "帮我预约", "我要预约", "我要挂号", "现在挂号", "已经预约")


def route_intent(message: str) -> str:
    """Route narrowly while keeping requests for instructions on the navigation path."""
    text = "".join(message.split())
    if any(word in text for word in _GUIDES["scope"].keywords):
        return "navigation"
    how_to = any(word in text for word in _INFORMATIONAL)
    if any(word in text for word in _GUIDES["reschedule"].keywords):
        return "reschedule"
    if any(word in text for word in _CANCEL):
        return "navigation" if how_to else "cancel"
    if any(word in text for word in _AVAILABILITY):
        return "availability"
    if any(word in text for word in _BOOKING):
        return "navigation" if how_to else "booking"
    return "navigation"


def guide_documents() -> list[dict]:
    return [guide.citation(guide_id) for guide_id, guide in _GUIDES.items()]


def get_guide(guide_id: str) -> dict | None:
    guide = _GUIDES.get(guide_id)
    return guide.citation(guide_id) if guide else None


def matched_guide_terms(message: str) -> list[str]:
    """Return only public vocabulary from the simulated guide catalog."""
    text = "".join(message.split()).lower()
    return list(dict.fromkeys(
        keyword for guide in _GUIDES.values() for keyword in guide.keywords if keyword in text
    ))


def retrieve_guidance(message: str, intent: str = "navigation") -> list[dict]:
    """Retrieve the most relevant versioned snippets, with an intent-specific anchor."""
    text = "".join(message.split())
    if any(word in text for word in _GUIDES["scope"].keywords):
        return [_GUIDES["scope"].citation("scope")]

    # Only the standalone demo uses lexical ranking.
    scores = {
        guide_id: sum(len(word) for word in guide.keywords if word in text)
        for guide_id, guide in _GUIDES.items()
        if guide_id != "scope"
    }
    primary = intent if intent in ("booking", "cancel", "availability", "reschedule") else max(scores, key=scores.get)
    ranked = sorted(scores, key=scores.get, reverse=True)
    related = [guide_id for guide_id in ranked if scores[guide_id] and guide_id != primary]
    return [_GUIDES[guide_id].citation(guide_id) for guide_id in [primary, *related[:1]]]


def grounded_advice(message: str, intent: str | None = None) -> dict:
    """The three specialist paths ground their response in retrieved source text."""
    intent = intent or route_intent(message)
    citations = retrieve_guidance(message, intent)
    return {
        "agent": _AGENT_NAMES.get(intent, "navigation"),
        "answer": citations[0]["text"],
        "citations": citations,
    }


class HospitalGuideUnavailable(RuntimeError):
    """The hospital corpus did not return a usable guide."""


class HospitalGuideEmbedding:
    """Compact local Chinese-friendly embeddings for the six simulated guides."""

    def __call__(self, input: list[str]):
        import numpy as np

        # shortcut: hashed character features need no model download; use a multilingual model for a larger corpus.
        vectors = []
        for text in input:
            vector = [0.0] * 2048
            for word in re.findall(r"[^\W_]+", text.lower()):
                for length in (1, 2, 3):
                    for start in range(len(word) - length + 1):
                        grams = word[start:start + length].encode("utf-8")
                        bucket = int.from_bytes(hashlib.blake2b(grams, digest_size=4).digest(), "big")
                        sign = -1 if bucket & (1 << 31) else 1
                        vector[bucket % len(vector)] += sign * length ** 2
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append(np.asarray(vector, dtype=np.float32) / norm)
        return vectors


def _indexed_text(guide: Guide) -> str:
    keywords = " ".join(guide.keywords)
    return f"{guide.title}\n{guide.text}\n{keywords} {keywords}"


_CANONICAL_GUIDES = {(guide.title, _indexed_text(guide)): guide_id for guide_id, guide in _GUIDES.items()}
_INDEXED_QUERIES = frozenset(content for _, content in _CANONICAL_GUIDES)
_INDEXED_TOPICS = {content: ident for (_, content), ident in _CANONICAL_GUIDES.items()}
_GUIDE_TERMS = frozenset(keyword for guide in _GUIDES.values() for keyword in guide.keywords)


def _guide_query(message, intent, *, public_terms_only=False, exact=False):
    terms = matched_guide_terms(message)
    if any(term in _GUIDES["scope"].keywords for term in terms):
        anchor = "scope"
    elif (exact and intent in _GUIDES) or intent in ("availability", "booking", "cancel", "reschedule"):
        anchor = intent
    else:
        anchor = None if terms else "navigation"

    if anchor:
        return _indexed_text(_GUIDES[anchor]), anchor
    if public_terms_only:
        return " ".join(terms), anchor
    return re.sub(r"请问|能不能|可不可以|能否|怎么|如何|需要|什么|[吗呢嘛]", " ", message).strip() or message, anchor


def _guide_relevance(terms):
    return {guide_id: overlap for guide_id, guide in _GUIDES.items()
            if guide_id != "scope" and (overlap := sum(len(term) for term in terms.intersection(guide.keywords)))}


def guide_rewrite_candidates(message, intent):
    query, anchor = _guide_query(message, intent, public_terms_only=True)
    if anchor:
        return {}
    relevant = _guide_relevance(set(query.split()))
    return {guide_id: _GUIDES[guide_id].title for guide_id in relevant
            if intent == "navigation" or guide_id == intent}


def _verified_citations(results, anchor):
    ids = _verified_source_ids(results)
    if anchor:
        if anchor not in ids:
            raise HospitalGuideUnavailable("未找到对应的挂号指南。")
        ids = [anchor]
    else:
        ids = [guide_id for guide_id in ids if guide_id != "scope"][:1]
    if not ids:
        raise HospitalGuideUnavailable("未找到可核验的挂号指南。")
    return [_GUIDES[guide_id].citation(guide_id) for guide_id in ids]


def _verified_source_ids(results):
    return list(dict.fromkeys(
        guide_id for result in results
        if isinstance(result.get("title"), str) and isinstance(result.get("content"), str)
        and (guide_id := _CANONICAL_GUIDES.get((result["title"], result["content"]))) is not None
    ))


class HospitalGuideSearch:
    """Use EchoMind's Chroma document and query path with a separate guide corpus."""

    COLLECTION_NAME = "echomind_hospital_guides_v1"
    COLLECTION_DESCRIPTION = "EchoMind simulated hospital guides v1"
    MANAGED_COLLECTION = COLLECTION

    def __init__(self, knowledge_base, managed=None):
        self.knowledge_base = knowledge_base
        self.managed = managed

    @classmethod
    def open(cls, path=None, *, host=None, port=8000, readonly=False):
        import chromadb

        from echomind_tools.knowledge_base import KnowledgeBase

        if readonly and not host:
            raise ValueError("The read-only hospital guide requires a Chroma host.")
        settings = chromadb.Settings(anonymized_telemetry=False)

        class HospitalKnowledgeBase(KnowledgeBase):
            COLLECTION_NAME = cls.COLLECTION_NAME

            def __init__(self):
                if host:
                    self._client = chromadb.HttpClient(host=host, port=port, settings=settings)
                    self._client.heartbeat()
                elif path is not None:
                    self._client = chromadb.PersistentClient(path=str(path), settings=settings)
                else:
                    raise ValueError("Provide the hospital Chroma host or a dedicated local path.")
                self._use_server = bool(host)
                options = {"name": self.COLLECTION_NAME, "embedding_function": HospitalGuideEmbedding()}
                if readonly:
                    self._collection = self._client.get_collection(**options)
                else:
                    self._collection = self._client.get_or_create_collection(
                        **options, metadata={"hnsw:space": "cosine", "description": cls.COLLECTION_DESCRIPTION},
                    )

        knowledge_base = HospitalKnowledgeBase()
        if not readonly:
            knowledge_base.add_documents(cls.seed_documents())
        if cls.MANAGED_COLLECTION is None:
            return cls(knowledge_base)
        chroma = knowledge_base._client
        store = (chroma.get_collection(cls.MANAGED_COLLECTION, embedding_function=None) if readonly
                 else chroma.get_or_create_collection(cls.MANAGED_COLLECTION, embedding_function=None))
        documents = (chroma.get_collection(DOCUMENT_COLLECTION, embedding_function=None) if readonly
                     else chroma.get_or_create_collection(
                         DOCUMENT_COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"},
                     ))
        return cls(knowledge_base, HospitalGuideStore(store, documents, HospitalGuideEmbedding()))

    def citation(self, guide_id):
        standard = get_guide(guide_id)
        return standard or (self.managed.citation(guide_id) if self.managed is not None else None)

    @staticmethod
    def seed_documents():
        return [{"title": guide.title, "content": _indexed_text(guide)} for guide in _GUIDES.values()]

    def retrieve(self, message: str, intent: str = "navigation") -> list[dict]:
        query, anchor = _guide_query(message, intent)
        try:
            results = self.knowledge_base.search(query, top_k=len(_GUIDES))
        except Exception as exc:
            logger.warning("Hospital Chroma query failed (%s)", type(exc).__name__)
            raise HospitalGuideUnavailable("暂时无法读取挂号指南。") from exc

        return _verified_citations(results, anchor)

    async def search_handler(self, params, context):
        query = params["query"]
        terms = query.split()
        if self.managed is not None and 1 <= len(terms) <= 2 and all(DOCUMENT_ID_PATTERN.fullmatch(term) for term in terms):
            return [
                {"content": match["text"], "title": match["title"], "managed_id": guide_id}
                for guide_id in terms if (match := await asyncio.to_thread(self.managed.citation, guide_id))
            ]
        if query not in _INDEXED_QUERIES and (not terms or set(terms) - _GUIDE_TERMS):
            raise HospitalGuideUnavailable("查询必须来自挂号指南词表。")
        results = await self.knowledge_base.search_handler(params, context)
        if self.managed is None:
            return results
        topics = {_INDEXED_TOPICS[query]} if query in _INDEXED_TOPICS else _guide_relevance(set(terms))
        for topic in sorted(topics):
            try:
                active = await asyncio.to_thread(self.managed.active, topic)
            except Exception as error:
                logger.warning("Optional hospital guide read failed (%s)", type(error).__name__)
                break
            if active:
                results.append({"content": active["text"], "title": active["title"], "managed_id": active["id"]})
        return results

    def advice(self, message: str, intent: str | None = None) -> dict:
        intent = intent or route_intent(message)
        citations = self.retrieve(message, intent)
        return {
            "agent": _AGENT_NAMES[intent],
            "answer": citations[0]["text"],
            "citations": citations,
            "retrieval_backend": "chromadb",
        }


@dataclass(frozen=True)
class MCPGuideResult:
    citations: list[dict]
    query_count: int
    reranked: bool
    model_reranked: bool = False


class HospitalMCPGuideSearch:
    def __init__(self, client, *, managed=None, clock=monotonic):
        self._client = client
        self._managed = managed
        self._clock = clock
        self._cache = OrderedDict()
        self._breaker = CircuitBreaker(failure_threshold=3, recovery_s=15)
        self._probing = False
        self._generation = 0
        self._cache_hits = 0
        self._mcp_attempts = 0
        self.protocol_version = client.protocol_version

    def invalidate(self):
        self._generation += 1
        self._cache.clear()

    def stats(self):
        return {"cached_queries": len(self._cache), "cache_hits": self._cache_hits,
                "mcp_attempts": self._mcp_attempts, "circuit_state": self._breaker.state.value}

    async def _search(self, text):
        if cached := self._cache.get(text):
            if self._clock() < cached[0]:
                self._cache.move_to_end(text)
                self._cache_hits += 1
                return cached[1]
            del self._cache[text]
        if self._probing or not self._breaker.allow():
            raise MCPToolError("hospital_mcp_circuit_open")
        probe = self._breaker.state == CircuitState.HALF_OPEN
        self._probing = probe
        generation = self._generation
        try:
            self._mcp_attempts += 1
            result = await self._client.search_handler({"query": text, "top_k": len(_GUIDES)})
        except MCPToolError:
            self._breaker.record_failure()
            raise
        else:
            self._breaker.record_success()
            if self._generation == generation:
                self._cache[text] = (self._clock() + 10, result)
                self._cache.move_to_end(text)
                if len(self._cache) > 24:
                    self._cache.popitem(last=False)
            return result
        finally:
            if probe:
                self._probing = False

    async def _supplement(self, batches, topic):
        if self._managed is None:
            return []
        try:
            active = await asyncio.to_thread(self._managed.active, topic)
        except Exception as error:
            logger.warning("Optional hospital guide verification failed (%s)", type(error).__name__)
            return []
        if active and any(
            row.get("managed_id") == active["id"] and row.get("title") == active["title"]
            and row.get("content") == active["text"] for items in batches for row in items
        ):
            return [active]
        return []

    async def retrieve(self, message, intent="navigation"):
        return (await self.retrieve_with_evidence(message, intent)).citations

    async def _append_managed(self, citations, batches, topic, message, *, include_documents, intent):
        citations.extend(await self._supplement(batches, topic))
        if self._managed is None or not include_documents or topic == "scope":
            return 0
        from workflows.hospital_language import outside_hospital_scope

        if outside_hospital_scope(message):
            return 0
        # Keep free-form search inside the application. Only document identifiers cross MCP.
        cleaned = re.sub(r"(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+|\d+", " ", message).strip()
        if not cleaned:
            return 0
        attempts = 0
        try:
            matches = await asyncio.to_thread(
                self._managed.search_documents, cleaned, topic=None if intent == "navigation" else topic, limit=2,
            )
            if not matches:
                return attempts
            attempts += 1
            hits = await self._search(" ".join(record["id"] for record in matches))
        except Exception as error:
            logger.warning("Optional hospital document retrieval failed (%s)", type(error).__name__)
            return attempts
        for match in matches:
            if any(hit.get("managed_id") == match["id"] and hit.get("title") == match["title"]
                   and hit.get("content") == match["text"] for hit in hits):
                citations.append(match)
        return attempts

    async def retrieve_with_evidence(self, message, intent="navigation", *, model_order=(), exact=False,
                                     include_documents=True):
        query, anchor = _guide_query(message, intent, public_terms_only=True, exact=exact)
        queries = [query]
        if not anchor:
            scores = _guide_relevance(set(query.split()))
            if not scores:
                raise HospitalGuideUnavailable("未找到可核验的挂号指南。")
            order = tuple(dict.fromkeys(item for item in model_order if isinstance(item, str) and item in scores
                                        and (intent == "navigation" or item == intent)))
            rewrite_id = order[0] if order else max(scores, key=scores.get)
            # A versioned guide rewrites the recognized public terms without forwarding the user's text.
            queries.append(_indexed_text(_GUIDES[rewrite_id]))

        batches = []
        try:
            for text in queries:
                batches.append(await self._search(text))
        except MCPToolError as exc:
            logger.warning("Hospital MCP guide search failed (%s)", exc)
            raise HospitalGuideUnavailable("暂时无法读取挂号指南。") from exc

        if anchor:
            citations = _verified_citations(batches[0], anchor)
            extra = await self._append_managed(citations, batches, anchor, message,
                                               include_documents=include_documents, intent=intent)
            return MCPGuideResult(citations, len(queries) + extra, False)

        ranks = {}
        for items in batches:
            for rank, guide_id in enumerate(_verified_source_ids(items), start=1):
                if guide_id in scores:
                    ranks[guide_id] = ranks.get(guide_id, 0.0) + 1 / rank
        if not ranks:
            raise HospitalGuideUnavailable("未找到可核验的挂号指南。")
        # Prefer the model order only when its exact rewrite retrieved the same verified source.
        verified_order = order if order and order[0] in _verified_source_ids(batches[1]) else ()
        best = next((guide_id for guide_id in verified_order if guide_id in ranks), None)
        if best is None:
            best = max(ranks, key=lambda guide_id: (scores[guide_id], ranks[guide_id]))
        citations = [_GUIDES[best].citation(best)]
        extra = await self._append_managed(citations, batches, best, message,
                                           include_documents=include_documents, intent=intent)
        return MCPGuideResult(citations, len(queries) + extra, True, bool(verified_order))


@asynccontextmanager
async def hospital_guide_backend(host, port, *, managed=None):
    from echomind_tools.connection import server_parameters
    from echomind_tools.stdio_client import connect_stdio

    params = server_parameters(chroma_host=host, chroma_port=port, hospital_guides=True)
    async with connect_stdio(params) as client:
        yield HospitalMCPGuideSearch(client, managed=managed)

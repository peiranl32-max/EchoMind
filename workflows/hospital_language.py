"""Interpret simulated appointment language with local signals and validated fields."""

import re
from dataclasses import dataclass, field, replace

from workflows.hospital_booking import CAMPUSES, DEPARTMENTS
from workflows.hospital_navigation import HospitalGuideEmbedding, matched_guide_terms, route_intent


_PHRASES = {
    "cancel": ("怎么退号", "取消预约", "撤销预约", "不想去了", "这个约不去了", "把挂号退了", "退掉这个约", "取消", "退号"),
    "reschedule": ("更改预约", "换个预约时段", "预约往后挪", "重新约个时间", "换个时间", "改期", "改约"),
    "availability": ("还有位置吗", "还空着几位", "哪天有空位", "有空位吗", "还有位吗", "有位置", "查余量", "没号", "查号", "余号", "满号", "有号", "号源"),
    "booking": ("帮我把号定下来", "把这个位置订上", "锁个号", "怎么挂号", "确认预约", "提交预约", "我要预约", "我要挂号"),
    "visit": ("第一次过去", "到院要带什么", "报到要带什么", "报到", "初诊", "复诊", "须知"),
    "navigation": ("住得更近", "哪个院区", "怎么看院区", "两边院区", "怎么去", "院区怎么选"),
}
_CLINICAL_SCOPE = re.compile(
    r"挂什么科|挂哪个科|选哪个科|看什么科|看哪个科|分诊|症状|诊断|吃什么药|用什么药|什么病|怎么治"
)
_CONDITION_CHANGE = re.compile(r"改到|改成|改为|改去|换到|换成|换去|换个|调整到|调整为|挪[到去往]|移[到去]|切[到换]|转到|日期(?:定|设|选)(?:在|为)")
_ACTION_APPOINTMENT = re.compile(r"预约|挂号|已经确认|改期|改约|这个约")
_CONFIRMED_APPOINTMENT = re.compile(r"已确认|已经确认|已经预约|原预约|已有预约")
_TIME_UNCLEAR = re.compile(r"晚一[点些]|早一[点些]|早一点|晚一点|推迟|提前|往后|往前")
_HOW = re.compile(r"怎么|如何|流程|规则|什么意思|怎么办|能在哪|怎么查|须知")
_CONDITION_EXCLUSION = re.compile(r"不想|不要|不用|不去|别改|不是|除外|以外|改不|不要改")
_CLAUSE_BOUNDARY = re.compile(r"[，,。！？?!；;]|另外|还有一个问题|同时|顺便|以及")
_TOPIC_CONJUNCTION = re.compile(
    r"(?:和|跟|与|及|并)(?=怎么|如何|改期|改约|退号|取消|确认预约)|以及|也(?:想问|想知道|告诉我)|还想知道"
)
_NEGATED_CLAUSE = re.compile(r"^(?:(?:请|先|暂时)\s*)*(?:不是|不要|不用|无需|别)")
_NEGATED_APPOINTMENT = re.compile(r"取消|退号|改期|改约|确认预约|更改预约")
_STATED_PREFERENCE = re.compile(
    r"^(?:我的常用(?:院区|科室)(?:是|为)|我(?:最喜欢|更喜欢|喜欢|偏好|更倾向(?:于)?|"
    r"(?:一般|通常|经常|平时|常)(?:都)?(?:会)?(?:优先)?(?:选(?:择)?|去|在|查|看|用)))"
)
_CONDITIONAL_MEMORY = re.compile(r"如果|假如|万一|或者|还是|是不是|也许|可能|引用|不是|不会|除了")
_DAYPART_WORDS = {
    "morning": ("上午", "早上", "早晨"),
    "afternoon": ("下午", "午后"),
    "evening": ("晚上", "夜间", "傍晚"),
}
_EXACT_TIME = re.compile(r"\d{1,2}[:：]\d{2}|[零〇一二两三四五六七八九十\d]{1,3}点(?:半|钟|[零〇一二两三四五六七八九十\d]{1,3}分)?")
_TOPICS = tuple(_PHRASES)
_EMBEDDING = HospitalGuideEmbedding()
_SIGNAL_WEIGHTS = {"model": 0.7, "embedding": 0.2, "rule": 0.1}


@dataclass(frozen=True)
class HospitalChatPlan:
    intent: str
    patch: dict[str, str] = field(default_factory=dict)
    lookup: bool = False
    clarification: str | None = None
    supporting_intents: tuple[str, ...] = ()
    trace: dict = field(default_factory=dict)
    model_candidates: tuple[str, ...] = ()
    daypart: str | None = None
    pending_time: bool = False

    def with_intent(self, intent, model_trace):
        return replace(self, intent=intent, trace={**self.trace, **model_trace, "intent": intent})

    def with_model_vote(self, selected, confidence, model_trace):
        scores = {
            candidate: (
                _SIGNAL_WEIGHTS["model"] * confidence * (candidate == selected)
                + _SIGNAL_WEIGHTS["embedding"] * self.trace["candidate_embedding_scores"][candidate]
                + _SIGNAL_WEIGHTS["rule"] * (candidate == self.trace["candidate_rule"])
            )
            for candidate in self.model_candidates
        }
        winner = max(self.model_candidates, key=scores.__getitem__)
        return self.with_intent(winner, {
            **model_trace, "model_vote": selected, "model_confidence": confidence,
            "fusion_scores": {name: round(score, 4) for name, score in scores.items()},
            "signal_weights": dict(_SIGNAL_WEIGHTS),
        })


def _embedding_vote(text):
    examples = [(topic, example) for topic, terms in _PHRASES.items() for example in terms]
    query, *vectors = _EMBEDDING([text, *(term for _, term in examples)])
    best = dict.fromkeys(_TOPICS, 0.0)
    for (topic, _), vector in zip(examples, vectors):
        best[topic] = max(best[topic], float(query @ vector))
    return sorted(best.items(), key=lambda item: item[1], reverse=True)


def public_intent_terms(message):
    """Project to fixed public phrases before any provider call."""
    text = "".join(message.split())
    terms = (*matched_guide_terms(text), *(term for values in _PHRASES.values() for term in values if term in text))
    return list(dict.fromkeys(terms))


def administrative_memory_signal(question, intent):
    """Restrict memory extraction to administrative clauses and explicit personal preference statements."""
    text = "".join(question.split())
    if outside_hospital_scope(text):
        return (), ()
    clauses = _active_clauses(text)
    topics = tuple(clause for clause in clauses if intent in _clause_topics(clause)
                   and not _CONDITION_EXCLUSION.search(clause))
    preferences = tuple(clause[match.end():] for clause in clauses
                        if (match := _STATED_PREFERENCE.match(clause))
                        and not (_CONDITION_EXCLUSION.search(clause) or _CONDITIONAL_MEMORY.search(clause)))
    return topics, preferences


def _clause_topics(text):
    results = []
    for clause in _active_clauses(text):
        for part in _TOPIC_CONJUNCTION.split(clause):
            if not _NEGATED_CLAUSE.match(part) and (topic := _topic(part)):
                results.append(topic)
    return tuple(dict.fromkeys(results))


def _active_clauses(text):
    return [clause for clause in _CLAUSE_BOUNDARY.split(text) if clause and not _NEGATED_CLAUSE.match(clause)]


def _topic(clause):
    hits = [(clause.find(term), -len(term), topic) for topic, terms in _PHRASES.items()
            for term in terms if term in clause]
    return min(hits)[-1] if hits else None


def _lookup_clause(clause):
    topic = _topic(clause)
    is_appointment_action = _ACTION_APPOINTMENT.search(clause) and (
        topic in ("reschedule", "cancel") or _CONDITION_CHANGE.search(clause)
    )
    return not _HOW.search(clause) and not is_appointment_action and (
        topic == "availability" or bool(_CONDITION_CHANGE.search(clause))
    )


def hospital_lookup_text(question):
    """Use condition-bearing clauses for search when the same turn also asks for guidance."""
    text = "".join(question.split())
    clauses = _active_clauses(text)
    if not any(_lookup_clause(clause) for clause in clauses):
        return question
    return "，".join(clause for clause in _CLAUSE_BOUNDARY.split(text) if clause and (
        _lookup_clause(clause) or (_topic(clause) is None and not _HOW.search(clause))
        or (_NEGATED_CLAUSE.match(clause) and not _NEGATED_APPOINTMENT.search(clause))
    ))


def _condition_patch(text, rule_patch):
    patch = dict(rule_patch or {})
    for field, items in (("campus", CAMPUSES), ("department", DEPARTMENTS)):
        matches = [key for key, label in items.items() if label in text or
                   (field == "campus" and label.removesuffix("区") in text)]
        if len(matches) > 1:
            return {}, "请确认要查哪个院区。" if field == "campus" else "请确认要查哪个科室。"
        if matches:
            patch[field] = matches[0]
    return patch, None


def interpret_hospital_chat(question, context, *, catalog, history=None, today=None, rule_patch=None, rule_error=None,
                            pending_time=False):
    """Only propose search context from locally verifiable field values."""
    text = "".join(question.split())
    local_pattern = route_intent(question)
    # The existing role hints, local lexical vote and vector score do not carry
    # raw text outside the process. The remote branch may resolve guide ambiguity.
    if outside_hospital_scope(text):
        return HospitalChatPlan("navigation", trace={
            "stage": "intent", "intent": "navigation", "pattern": local_pattern,
            "embedding": None, "model": None, "status": "out_of_scope", "model_calls": 0,
        })

    topics = _clause_topics(text)
    ranked = _embedding_vote(text)
    embedding, score = ranked[0]
    trace = {
        "stage": "intent", "intent": None, "pattern": local_pattern, "embedding": embedding if score >= 0.36 else None,
        "embedding_score": round(score, 3), "model": None, "model_calls": 0, "status": "local_fusion",
    }

    def plan(intent, *, patch=None, lookup=False, clarification=None, supporting=(), candidates=(),
             daypart=None, pending=False):
        status = "clarification" if clarification else trace["status"]
        signals = {}
        if candidates:
            signals = {"candidate_rule": topics[0] if topics else local_pattern,
                       "candidate_embedding_scores": {name: value for name, value in ranked if name in candidates}}
        return HospitalChatPlan(
            intent=intent, patch=patch or {}, lookup=lookup, clarification=clarification, supporting_intents=supporting,
            trace={**trace, **signals, "intent": intent, "status": status}, model_candidates=candidates,
            daypart=daypart, pending_time=pending,
        )

    lookup_text = hospital_lookup_text(question)
    lookup_clauses = _active_clauses(text)
    requested_change = bool(_CONDITION_CHANGE.search(lookup_text))
    asking_availability = any(_lookup_clause(clause) for clause in lookup_clauses)
    dayparts = [part for part, words in _DAYPART_WORDS.items() if any(word in lookup_text for word in words)]
    daypart = dayparts[0] if len(dayparts) == 1 else None
    time_followup = pending_time and not topics and not _HOW.search(text) and (
        bool(dayparts) or "date" in (rule_patch or {})
    )
    if _TIME_UNCLEAR.search(lookup_text) and not dayparts and "date" not in (rule_patch or {}):
        return plan("availability", clarification="你想查当天更早或更晚的时段，还是换一个就诊日期？"
                    "请告诉我上午、下午、晚上或新的日期。", pending=True)
    if rule_error and (asking_availability or time_followup):
        return plan("availability", clarification=rule_error)
    if asking_availability or time_followup:
        if _CONDITION_EXCLUSION.search(lookup_text) or any(
            _NEGATED_CLAUSE.match(clause) for clause in _CLAUSE_BOUNDARY.split(lookup_text)
        ):
            return plan("availability", clarification="请直接说明要查的院区、科室和就诊日期。")
        if len(dayparts) > 1 or _EXACT_TIME.search(lookup_text):
            return plan("availability", clarification="请选一个时段：上午、下午或晚上。也可以使用号源列表选具体时间。",
                        pending=True)
        patch, issue = _condition_patch(lookup_text, rule_patch)
        if issue:
            return plan("availability", clarification=issue)
        if requested_change and not patch and not daypart:
            return plan("availability", clarification="请说明要改到哪个院区、科室或日期。")
        return plan("availability", patch=patch, lookup=True, daypart=daypart,
                    supporting=tuple(topic for topic in topics if topic != "availability"))

    if len(topics) == 1:
        # Booking words inside a relative-day request may refer to an already
        # confirmed appointment. Keep them advisory; only classify the guide.
        primary = topics[0]
        if (primary == "reschedule" and _HOW.search(text) and _CONFIRMED_APPOINTMENT.search(text)
                and not any(word in text for word in ("改期", "改约"))):
            return plan(primary, candidates=("reschedule", "booking"))
        return plan(primary)
    if topics:
        primary, *others = topics
        return plan(primary, supporting=tuple(others))
    if local_pattern != "navigation":
        return plan(local_pattern)
    if score >= 0.5:
        second, second_score = ranked[1]
        candidates = ((embedding, second) if second_score >= 0.42 and score - second_score < 0.10
                      and public_intent_terms(text) else ())
        return plan(embedding, candidates=candidates)
    return plan("navigation")


def outside_hospital_scope(question):
    return bool(_CLINICAL_SCOPE.search(question))


def can_reroute_guide(question, intent):
    """Only unclassified administrative guidance may move to a peer role."""
    return intent in {"navigation", "visit"} and not outside_hospital_scope(question) and (
        not _clause_topics("".join(question.split()))
    )

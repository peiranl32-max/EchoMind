"""Conservative, local discourse scope for routing evidence, not intent prediction.

Explicit denials and resolved clauses are not auxiliary tasks. Past time alone
does not mean resolved: keep it unless a new focus makes it background, and keep
explicitly ongoing/renewed requests. This is a bounded rule layer, not general
natural-language understanding; the original request is never rewritten.
"""
import re
from dataclasses import dataclass
from typing import Tuple


_SPLIT = re.compile(
    r"([，,。；;！？!?\n]+|(?<!\d)\.(?!\d)|"
    r"(?:但是|不过|而是|但|同时|并且|以及|而且)|"
    r"(?=现在|目前|当前|这次|本次|只想|只问|只需要|仅需|仅想|只是想)|"
    r"\b(?:but|however|and|now)\b)", re.I
)
_DENIED = re.compile(
    r"不是(?:要|想|需要)|并非(?:要|想|需要)|不(?:想|要|需要|用|必)|无[需须]|别(?:再)?|"
    r"不涉及|暂不(?:处理|查|考虑)|不再(?:需要|申请|要求)|"
    r"不(?:退款|退货|退费|退钱|开发票|开票)|"
    r"\b(?:do not|don't|not)\s+(?:want|need|request|asking for)\b|"
    r"\bno\s+(?:refund|invoice)\s+(?:needed|required)\b", re.I
)
_NO_PROBLEM = re.compile(
    r"(?:没有|并未|未曾|不再)(?:出现过|发生过|遇到过|出现|发生|遇到)?\s*"
    r"(?:登录失败|登录异常|报错|报401|报500|错误|故障|崩溃|闪退|401|500|重复扣款|多扣)|"
    r"\bno\s+(?:errors?|crashes?)\b", re.I
)
_DOUBLE_NEGATION = re.compile(r"(?:不是|并非)(?:不|没)|(?:不能|不可以)(?:不|没)")
_ONGOING = re.compile(
    r"(?:未|没(?:有)?)(?:解决|修好|修复|处理完|恢复)|尚未|仍(?:然)?(?:未|没|不|无法|不能|失败|报|存在)|"
    r"还没(?:到账|收到|退回)|还在|依旧|一直|至今|又(?:报|出现)|从.{0,12}开始|"
    r"\b(?:still|unresolved|not resolved|not fixed|not received)\b", re.I
)
_RESOLVED = re.compile(
    r"已(?:经)?(?:解决|修复|修好|恢复|处理好|处理完|到账)|"
    r"解决了|修好了|恢复了|处理好了|处理完了|已经好了|"
    r"\balready\s+(?:fixed|resolved)|\b(?:issue|problem|error)\s+(?:is|was)\s+resolved\b", re.I
)
_HISTORY = re.compile(r"之前|此前|以前|上次|曾经|当时|历史|过去|去年|上周|上个月|前几天|前两天|昨天|\bpreviously\b", re.I)
_BACKGROUND = re.compile(r"仅作背景|只作背景|只是背景|仅供参考|作为背景|\bfor background only\b", re.I)
_REQUEST = re.compile(r"(?:请|帮|麻烦|希望|想|需要|要).*(?:排查|核实|处理|查询|查|咨询|问|申请|解决)|\b(?:please|help|investigate|check)\b", re.I)
_FOCUS = re.compile(r"现在|目前|当前|这次|本次|只想|只问|只需要|仅需|仅想|只是想|\bnow\b", re.I)
_ONLY = re.compile(r"(?:只|仅)(?:想|问|需|咨询|处理|要)|\bonly\b", re.I)
_QUESTION = re.compile(r"是否|有没有|是不是|吗|了没|\b(?:whether|has it|is it)\b", re.I)
_REFERENCE_DENIAL = re.compile(
    r"(?:这个|那个|这件事|这项|该问题).*(?:不用|不要|无需|不需要)|"
    r"(?:不需要|不要|不用(?:再)?(?:处理|管)|无需(?:再)?处理).*(?:了|这个|该问题)"
)


@dataclass(frozen=True)
class RequestScope:
    active_text: str
    excluded: Tuple[Tuple[str, str], ...]


@dataclass
class _Clause:
    text: str
    state: str
    has_topic: bool
    historical: bool
    request: bool
    force_current: bool = False
    denied_request: bool = False


def routing_scope(message: str, topic_terms: Tuple[str, ...]) -> RequestScope:
    """Return routing-only evidence. No models, history lookup, or intent labels.

    Scope is clause-local. An explicit continuation without a new topic (e.g.
    “现在还没解决”) refers to the preceding topic. Bare historical symptoms stay
    eligible when no newer focus exists, rather than being assumed resolved.
    """
    clauses = []
    previous_topic = None
    parts = _SPLIT.split(message)
    for index in range(0, len(parts), 2):
        text = parts[index]
        connector = parts[index - 1].lower() if index else ""
        text = text.strip()
        if not text:
            continue
        lower = text.lower()
        has_topic = any(term in lower for term in topic_terms)
        ongoing = bool(_ONGOING.search(text))
        question = bool(_QUESTION.search(text))
        if _DOUBLE_NEGATION.search(text):
            state = "active"  # Ambiguous double negation must not silently remove a task.
        elif _DENIED.search(text) or (_NO_PROBLEM.search(text) and not question):
            state = "negated"
        elif _BACKGROUND.search(text):
            state = "background"
        elif ongoing:
            state = "active"
        elif _RESOLVED.search(text) and not question:
            state = "resolved"
        elif _RESOLVED.search(text) and question:
            state = "active"  # Asking whether it was fixed does not assert resolution.
        elif _HISTORY.search(text):
            state = "historical"
        else:
            state = "active"
        clause = _Clause(text, state, has_topic, bool(_HISTORY.search(text)),
                         bool(_REQUEST.search(text)) or (question and has_topic),
                         denied_request=bool(_DENIED.search(text)))
        # Coordinate lists share an explicit denial unless a new request/status
        # starts. Contrastive connectors do not inherit it.
        if (clauses and clauses[-1].denied_request and connector in ("以及", "并且", "而且", "and")
                and not clause.request and not ongoing and not _FOCUS.search(text)
                and not re.match(r"^(?:请|帮|麻烦|排查|核实|查询)", text)):
            clause.state = "negated"
            clause.denied_request = True
        # Do not let a status for a newly named topic relabel an earlier one.
        if not has_topic and previous_topic is not None:
            previous = clauses[previous_topic]
            if state == "negated" and _REFERENCE_DENIAL.search(text):
                previous.state = "negated"
                previous.denied_request = True
            elif state == "resolved":
                previous.state = "resolved"
            elif (ongoing or clause.request or question) and previous.state in ("historical", "resolved"):
                previous.state = "active"
                previous.force_current = True
        clauses.append(clause)
        if has_topic:
            previous_topic = len(clauses) - 1

    focuses = [c for c in clauses if c.has_topic and c.state == "active"
               and (_FOCUS.search(c.text) or c.request)]
    for clause in clauses:
        other_focus = any(c is not clause for c in focuses)
        only_other_focus = any(c is not clause and _ONLY.search(c.text) for c in focuses)
        if clause.historical and not clause.request and not clause.force_current:
            if clause.state == "historical" and other_focus:
                clause.state = "background"
            elif clause.state == "active" and only_other_focus:
                clause.state = "background"

    active = [c.text for c in clauses if c.state in ("active", "historical")]
    excluded = tuple((c.text, c.state) for c in clauses if c.state not in ("active", "historical"))
    return RequestScope("；".join(active), excluded)

"""Per-decision, role-scoped projections of durable task state.

Budgets use the size of compact UTF-8 JSON. The estimate is comparable across
offline variants, not a tokenizer or a guarantee for a provider's context limit.
"""

import hashlib
import json
from copy import deepcopy
from itertools import zip_longest


def _encoded(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def estimate(value) -> int:
    """Count four UTF-8 bytes as one estimated token, rounding up."""
    return (len(_encoded(value)) + 3) // 4


def _visible(history, role):
    for index, item in enumerate(history):
        if isinstance(item, str):
            yield index, item, "turn"  # Plain strings are explicitly shared.
            continue
        if (not isinstance(item, dict) or not isinstance(item.get("role"), str) or not item["role"]
                or not isinstance(item.get("text"), str) or item.get("kind", "turn") not in ("turn", "memory")):
            raise ValueError("Expected shared text or a role-scoped history item")
        if item["role"] == role:
            yield index, item["text"], item.get("kind", "turn")


def _prioritized(entries):
    # Two newest turns, then one retrieved summary. Either class can borrow
    # unused capacity from the other. Restore chronological order afterward.
    turns = (row for row in reversed(entries) if row[2] == "turn")
    memories = (row for row in reversed(entries) if row[2] == "memory")
    seen = set()
    for group in zip_longest(turns, turns, memories):
        for item in group:
            if item and item[1] not in seen:
                seen.add(item[1])
                yield item


def _compact_results(context, limit):
    """Retain recent tools first, dropping complete large fields before small ones."""
    remaining = limit - len(_encoded(context))
    archived = []
    for name, result in context["results"].items():
        if remaining >= 0:
            break
        raw = _encoded(result)
        partial = {"_result_sha256": hashlib.sha256(raw).hexdigest()}
        saving = len(raw) - len(_encoded(partial))
        if saving <= 0:
            continue
        remaining += saving
        archived.append((result, partial))
        context["results"][name] = partial
    if remaining < 0:
        raise ValueError("Context budget cannot hold task facts and tool references")
    for result, partial in reversed(archived):
        # Replace the two braces of a standalone field with one comma.
        sizes = ((len(_encoded({k: v})) - 1, k) for k, v in result.items())
        for size, field in sorted(sizes):
            if size > remaining:
                break
            partial[field] = result[field]
            remaining -= size
    return remaining


def build_context(
    facts: dict, history: list[str | dict], results: dict[str, dict], budget: int,
    *, structured: bool = True, role: str = "", handoff: dict | None = None,
) -> dict:
    """Project one task without mutating its checkpoint.

    The caller provides trusted facts, tool results ordered oldest to newest,
    shared strings or {role, text, kind?} entries, and an optional explicit
    inter-role handoff. Both variants reserve space for the entire handoff.
    A _result_sha256 marker identifies partial evidence by the canonical
    digest of the full receipt.
    The caller must retain the receipt and scope access to the owning task.
    """
    if type(budget) is not int or budget <= 0 or not isinstance(role, str):
        raise ValueError("Expected a positive integer budget and a string role")
    if any(not isinstance(row, dict) or "_result_sha256" in row for row in results.values()):
        raise ValueError("Expected complete tool results")
    entries = list(_visible(history, role))
    context = {"facts": facts, "results": dict(results), "history": [], "role": role}
    if handoff is not None:
        if not isinstance(handoff, dict):
            raise ValueError("Expected an object handoff")
        context["handoff"] = handoff
    limit = 4 * budget
    if structured:
        remaining = _compact_results(context, limit)
        candidates = _prioritized(entries)
    else:
        # Ablation control. Read the newest whole events in a flat timeline
        # of task input, history, then tool observations. Stop at first overflow.
        context["facts"] = {}
        remaining = limit - len(_encoded(context))
        if remaining < 0:
            for name in results:
                del context["results"][name]
                if len(_encoded(context)) <= limit:
                    return deepcopy(context)
            raise ValueError("Context budget cannot hold the role and envelope")
        candidates = reversed(entries)

    selected = []
    for index, text, _ in candidates:
        cost = len(_encoded(text)) + bool(selected)
        if cost > remaining:
            if not structured:
                break
            continue
        selected.append((index, text))
        remaining -= cost
    context["history"] = [text for _, text in sorted(selected)]
    if not structured and len(selected) == len(entries) and len(_encoded(facts)) - 2 <= remaining:
        context["facts"] = facts
    return deepcopy(context)

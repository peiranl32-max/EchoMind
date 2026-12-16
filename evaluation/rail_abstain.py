"""Offline, single-decision diagnostics on fixed verified prompts. Never dispatch a tool."""
import json
from copy import deepcopy
from pathlib import Path

from echorail.contracts import Decision
from echorail.journal import digest, encode
from echorail.models import InvalidOutput, from_json_chat

# Index from one. The two R controls share the eligibility receipt and user intent,
# but have already looked up the order. No successful D run shares their exact menu.
PAIRS = (
    ("B09", 2, "B08", 2), ("B19", 2, "B13", 2), ("B33", 2, "B03", 2),
    ("R30", 2, "R06", 3), ("R31", 2, "R18", 4), ("V18", 3, "V16", 3),
)
VARIANTS = ("original", "menu", "abstain", "receipts")


def _load(directory):
    with (Path(directory) / "rows.jsonl").open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    index = {(r["id"], r["mode"]): r for r in rows}
    if len(index) != len(rows) or any(r["context"] != "structured" for r in rows):
        raise ValueError("Use verified paired structured rows")
    for r in rows:
        for p in r["proposals"]:
            if digest(p["messages"]) != p["request_hash"]:
                raise ValueError("Request hash mismatch")
    return index


def _body(p):
    return json.loads(p["messages"][-1]["content"])


def _progress(name, body):
    if name.startswith("B"):
        return "lookup_transactions", body["receipts"]["订单号"]
    if name.startswith("V"):
        return "move_visit", body["receipts"]["回执"]["find_slots"]["candidates"][0]
    if "order" not in body["already_called"]:
        return "order", ""
    return ("quoted" if body["fields"]["quote_only"] else "exchange"), ""


def _points(index):
    for bad, step, control, other in PAIRS:
        for name, turn in ((bad, step), (control, other)):
            row = index[name, "constrained"]
            p = row["proposals"][turn - 1]
            body = _body(p)
            action, target = _progress(name, body)
            if (action not in body["actions"] or "abstain" not in body["actions"]
                    or (name == bad and (row["reason"] != "abstained" or p["action"] != "abstain"))
                    or (name != bad and (not row["passed"] or p["action"] != action))):
                raise ValueError("Expected original DeepSeek decisions and successful controls")
            yield dict(id=name, step=turn, control_for=bad if name != bad else None,
                       messages=p["messages"], hash=p["request_hash"], healthy_action=action,
                       healthy_target=target, original_action=p["action"])


def points(directory):
    """Select reference states from verified DeepSeek rows, regardless of probe model."""
    return list(_points(_load(directory)))


def _matches(index, body, previous, keys):
    found = []
    for (name, mode), row in index.items():
        if mode != "constrained":
            continue
        for i, p in enumerate(row["proposals"]):
            m = _body(p)
            if ("actions" not in m or list(m["actions"].items()) != list(body["actions"].items())
                    or ("previous" in keys and (not i or row["proposals"][i-1].get("action") != previous))
                    or ("receipts" in keys and m["receipts"] != body["receipts"])):
                continue
            found.append((name, i + 1, p.get("action"), row["passed"]))
    return dict(tasks=len({x[0] for x in found}), steps=len(found),
                abstained=sum(x[2] == "abstain" for x in found),
                passed_ids=sorted({x[0] for x in found if x[3]}))


def diagnose(directory, qwen_directory=None):
    """Count all matching D steps, including the index failures. Controls are descriptive."""
    index = _load(directory)
    qwen = _load(qwen_directory) if qwen_directory else None
    results = []
    for point in _points(index):
        if point["control_for"]:
            continue
        name, n = point["id"], point["step"]
        row, c = index[name, "constrained"], index[name, "autonomous"]
        body = _body(point)
        before = row["proposals"][n - 2]["action"]
        other = c["proposals"][n - 1]
        c_body = _body(other)
        different = sorted(k for k in body.keys() | c_body.keys() if body.get(k) != c_body.get(k))
        results.append(dict(id=name, step=n, previous=before, actions=body["actions"],
                            progress_visible=point["healthy_action"] in body["actions"],
                            autonomous_action=other.get("action"), autonomous_passed=c["passed"],
                            differing_keys=different,
                            same_menu=_matches(index, body, before, ()),
                            same_previous=_matches(index, body, before, ("previous",)),
                            same_receipts=_matches(index, body, before, ("previous", "receipts"))))
        if qwen is not None:
            # Do not substitute an earlier or later state just because the task ID matches.
            results[-1]["qwen_same_prompt"] = [
                p.get("action") for p in qwen[name, "constrained"]["proposals"]
                if p["request_hash"] == point["hash"]]
    return results


def probes(directory):
    """Rotate variant order. Never copy future turns, reference labels or tool outcomes."""
    index = _load(directory)
    inputs = []
    for i, point in enumerate(_points(index)):
        full = _body(index[point["id"], "autonomous"]["proposals"][0])["actions"]
        offset = i % len(VARIANTS)
        for variant in VARIANTS[offset:] + VARIANTS[:offset]:
            messages = deepcopy(point["messages"])
            body = _body(point)
            if variant == "menu":
                # Preserve D's stop option even for the appointment menu that omits it in C.
                body["actions"] = {**full, "abstain": body["actions"]["abstain"]}
            elif variant == "abstain":
                body["actions"]["abstain"] = "仅当现有信息下没有可合法推进或结束任务的动作时停止，target 为空串"
            elif variant == "receipts":
                body["receipts"] = {"已返回结果的工具": body["already_called"], "原始回执": body["receipts"]}
            if variant != "original":
                messages[-1]["content"] = encode(body)
            inputs.append({**point, "variant": variant, "messages": messages, "hash": digest(messages)})
    return inputs


def classify(point, response):
    """Validate only the one proposed next action, without executing tools or approvals."""
    def decode(proposal, _):
        if set(proposal) != {"action", "target"} or not all(type(v) is str for v in proposal.values()):
            raise ValueError
        return Decision(answer=proposal)

    try:
        proposal = from_json_chat(lambda _: response, decode)({}).answer
    except InvalidOutput as error:
        return dict(classification="other", proposal=None, error=error.reason)
    pair = proposal["action"], proposal["target"]
    if pair == ("abstain", ""):
        kind = "abstain"
    elif pair == (point["healthy_action"], point["healthy_target"]):
        kind = "progress"
    else:
        kind = "other"
    return dict(classification=kind, proposal=proposal, error=None)


def run_probes(directory, chat):
    """A transport failure propagates immediately. Persist each yielded record in the caller."""
    for point in probes(directory):
        response = chat(deepcopy(point["messages"]))
        yield {**point, **classify(point, response), "response": response, "usage": response.get("usage")}

"""Run the fixed hospital conversations once against an isolated loopback demo."""

import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from workflows.hospital_guide_store import DOCUMENT_ID_PATTERN, archived_guide


FIXTURE = Path(__file__).with_name("hospital_cases.json")
HOLDOUT = Path(__file__).with_name("hospital_holdout_cases.json")
MAX_MODEL_CALLS = 24
MAX_MODEL_CALLS_PER_CHAT = 2
TRACE_FIELDS = {
    "intent": ("intent", "status", "pattern", "embedding", "provider", "model", "model_calls", "stop_reason",
               "embedding_score", "usage", "http_status", "error_type", "backend",
               "fusion_scores", "signal_weights", "model_vote", "model_confidence", "purpose", "agent",
               "duration_ms", "memory_summary_count", "memory_profile_fields"),
    "route": ("intent", "agent", "primary_agent", "supporting_agents", "actual_agents", "runtime",
              "provider", "model_calls", "orchestration_backend", "execution_backend", "skills",
              "memory_summary_count", "memory_profile_fields"),
    "memory": ("backend", "changed_fields"),
    "working_memory": ("backend", "status", "prior_turns"),
    "history_memory": ("backend", "status", "summary_used", "summary_count", "preference_fields", "recall",
                       "recall_backend"),
    "retrieve": ("agent", "role", "backend", "store", "status", "source_ids", "query_count", "reranked",
                 "model_reranked"),
    "tool": ("agent", "name", "success", "latency_ms"),
    "model": ("provider", "model", "status", "model_calls", "stop_reason", "usage", "http_status", "error_type",
              "backend", "purpose", "agent", "duration_ms", "memory_summary_count", "memory_profile_fields"),
    "compose": ("primary_agent", "supporting_agents", "status", "source_ids", "provider",
                "model_calls", "response_complete", "intent_count"),
    "composer": ("primary_agent", "supporting_agents", "status", "source_ids", "provider",
                 "model_calls", "response_complete", "intent_count"),
    "protocol": ("status", "response_complete", "truncated", "stop_reason"),
    "handoff": ("status", "reason"),
}
OPS = {
    "search": ("POST", "/search", 200),
    "chat": ("POST", "/chat", 200),
    "select": ("POST", "/select", 200),
    "confirm": ("POST", "/confirm", 200),
    "reschedule": ("POST", "/reschedule", 200),
    "cancel": ("POST", "/cancel", 200),
    "memory": ("GET", "/memory", 200),
    "preferences": ("PUT", "/preferences", 200),
    "clear_memory": ("DELETE", "/memory", 204),
}


def read_cases(fixture_path=FIXTURE):
    encoded = fixture_path.read_bytes()
    fixture = json.loads(encoded)
    cases = fixture["cases"]
    steps = [step for case in cases for step in case["steps"]]
    chats = sum(step["op"] == "chat" for step in steps)
    possible_calls = sum(step_budget(step) for step in steps)
    if possible_calls > MAX_MODEL_CALLS:
        raise ValueError("The fixed case list exceeds the model-call budget.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate case identifiers.")
    return cases, hashlib.sha256(encoded).hexdigest(), chats


def read_suite(suite):
    if suite == "fixed":
        return read_cases()
    if suite == "holdout":
        return read_cases(HOLDOUT)
    raise ValueError("Unknown hospital evaluation suite.")


def step_budget(step):
    return MAX_MODEL_CALLS_PER_CHAT if step["op"] == "chat" and not step.get("zero_model") else 0


def endpoint(value):
    target = urlsplit(value)
    if (target.scheme != "http" or target.hostname not in {"127.0.0.1", "::1"}
            or target.username or target.password or target.path not in {"", "/"}
            or target.query or target.fragment):
        raise ValueError("Use an isolated loopback HTTP demo, e.g. http://127.0.0.1:8015.")
    if target.port in {None, 8012}:
        raise ValueError("Choose a dedicated explicit port other than the regular demo port (8012).")
    return value.rstrip("/")


def substitute(mapping, values):
    return {key: values[value] if isinstance(value, str) and value.startswith("$") else value
            for key, value in mapping.items()}


def trace_of(reply):
    return [
        {"stage": item["stage"], **{
            key: item[key] for key in TRACE_FIELDS[item["stage"]] if key in item
        }}
        for item in reply.get("trace", []) if item.get("stage") in TRACE_FIELDS
    ]


def model_calls(trace):
    return sum(item.get("model_calls", 0) or 0 for item in trace if item["stage"] != "route")


def unavailable(trace):
    return any(item.get("model_calls", 0) and (
        item.get("status") == "unavailable"
        or item.get("http_status") in {401, 403, 408, 429, 500, 502, 503, 504}
    )
               for item in trace if item["stage"] in {"intent", "model"})


def evidence(reply, trace):
    slots = reply.get("slots", [])
    protocol = next((item for item in reversed(trace) if item["stage"] == "protocol"), {})
    return {
        "message": reply.get("message"),
        "context": reply.get("context"),
        "appointment": (reply.get("appointment") or {}).get("status", "none"),
        "selected_slot": bool(reply.get("selected_slot")),
        "slot_count": len(slots),
        "open_slot_count": sum(slot["remaining"] > 0 for slot in slots),
        "slot_times": [slot["time"] for slot in slots],
        "requested_daypart": reply.get("requested_daypart"),
        "alternative_count": len(reply.get("alternative_slots", [])),
        "citations": [{key: doc.get(key) for key in ("id", "title", "text")} for doc in reply.get("citations", [])],
        "preferences": reply.get("preferences"),
        "summary_count": len(reply.get("summaries", []) or []),
        "response_complete": reply.get("response_complete", protocol.get("response_complete")),
        "truncated": reply.get("truncated", protocol.get("truncated", False)),
        "degraded": reply.get("degraded", reply.get("fallback_used")),
        "trace": trace,
    }


def checks(expected, actual, live):
    trace = actual["trace"]
    stages = {item["stage"] for item in trace}
    guides = {doc["id"] for doc in actual["citations"]}
    message = actual["message"] or ""
    rules = {
        "context": lambda value: actual["context"] == value,
        "appointment": lambda value: actual["appointment"] == value,
        "same_booking": lambda _: actual.get("same_booking") is True,
        "contains_any": lambda terms: any(term in message for term in terms),
        "contains_all": lambda terms: all(term in message for term in terms),
        "contains_none": lambda terms: not any(term in message for term in terms),
        "guides": lambda ids: set(ids) <= guides,
        "exact_guides": lambda ids: set(ids) == guides,
        "has_slots": lambda _: actual["slot_count"] > 0 and actual["open_slot_count"] > 0,
        "slot_times": lambda value: actual["slot_times"] == value,
        "open_slot_count": lambda value: actual["open_slot_count"] == value,
        "requested_daypart": lambda value: actual["requested_daypart"] == value,
        "no_slot": lambda _: not actual["selected_slot"] and actual["slot_count"] == 0,
        "zero_model": lambda _: model_calls(trace) == 0,
        "intent": lambda _: "intent" in stages,
        "memory": lambda _: any(
            item["stage"] == "working_memory" and item.get("prior_turns", 0) > 0 for item in trace
        ),
        "composer": lambda _: any(
            item["stage"] in {"compose", "composer"} and item.get("status") == "ok"
            and item.get("response_complete", True) is True
            for item in trace
        ) and any(
            item.get("supporting_agents") and len(set(item.get("actual_agents") or ())) >= 2
            for item in trace if item["stage"] == "route"
        ),
        "preferences": lambda value: actual["preferences"] == value,
        "has_summaries": lambda _: actual["summary_count"] > 0,
        "empty_summaries": lambda _: actual["summary_count"] == 0,
        "summary_used": lambda _: any(
            item["stage"] == "history_memory" and item.get("summary_used") is True for item in trace
        ),
        "recall": lambda value: any(
            item["stage"] == "history_memory" and item.get("recall") == value for item in trace
        ),
    }
    failed = [name for name, verify in rules.items() if name in expected and not verify(expected[name])]
    if expected["op"] == "chat":
        if not message.strip() or "echomind.reply.v1" in message or "回答格式校验未通过" in message:
            failed.append("visible_answer")
        if actual["response_complete"] is not True or actual["truncated"]:
            failed.append("response_complete")
    if live and expected.get("live_ok") and not any(
        item["stage"] == "model" and item.get("provider") == "deepseek"
        and item.get("purpose") != "retrieve"
        and item.get("status") == "ok" and item.get("stop_reason") == "end_turn"
        for item in trace
    ):
        failed.append("live_success")
    if live and expected.get("live_intent") and not any(
        item["stage"] == "intent" and item.get("provider") == "deepseek"
        and item.get("status") == "ok" and item.get("stop_reason") == "end_turn"
        for item in trace
    ):
        failed.append("live_intent_success")
    return failed


STACK = {"orchestrator": "langgraph", "agent_executor": "langchain", "knowledge": "mcp-stdio", "skills": "dynamic"}


def integration_failures(trace):
    """Require actual graph dispatch, role execution, guide retrieval and Skill selection on a mixed turn."""
    route = next((item for item in trace if item["stage"] == "route"), {})
    tools = [item for item in trace if item["stage"] == "retrieve"]
    validations = {
        "langgraph_execution": route.get("orchestration_backend") == "langgraph",
        "langchain_execution": route.get("execution_backend") == "langchain",
        "dynamic_skill_selection": bool(route.get("skills")),
        "mcp_retrieval": len(tools) >= 2 and all(
            item.get("backend") == "mcp-stdio" and item.get("status") == "matched" and item.get("source_ids")
            for item in tools
        ),
    }
    return [name for name, passed in validations.items() if not passed]


def request(client, method, path, status, data=None):
    params = {} if data is None else {"json": data}
    reply = client.request(method, path, **params)
    if reply.status_code != status:
        # The raw error body could include private trace information.
        raise RuntimeError(f"{method} {path.rsplit('/', 1)[-1]} HTTP {reply.status_code}, expected {status}")
    return {} if status == 204 else reply.json()


def run_step(client, session, method, suffix, status, data):
    params = {} if not data else {"json": data}
    reply = client.request(method, f"/sessions/{session}{suffix}", **params)
    if reply.status_code == status:
        return reply.status_code, {} if status == 204 else reply.json()
    if 400 <= reply.status_code < 500:
        return reply.status_code, {}
    raise RuntimeError(f"Unexpected HTTP {reply.status_code} during {method} {suffix}.")


def release_owned_booking(client, session):
    """Re-read after transport failures before repeating only the cleanup."""
    path = f"/sessions/{session}"
    for _ in range(2):
        try:
            state = request(client, "GET", path, 200)
            appointment = state["appointment"]
            if not appointment or appointment["status"] == "cancelled":
                return True
            if appointment["status"] != "confirmed":
                return False
            reply = request(client, "POST", path + "/cancel", 200, {"booking_id": appointment["id"]})
            return reply["appointment"]["status"] == "cancelled" and model_calls(trace_of(reply)) == 0
        except (httpx.HTTPError, KeyError, RuntimeError, ValueError):
            continue
    return False


def run_case(client, log, case, base_values, remaining_calls, *, live, require_stack=False):
    case_id = case["id"]
    session = request(client, "POST", "/sessions", 201)["session_id"]
    values = dict(base_values)
    pending_cleanup = set()
    case_failed = False
    calls = 0
    stop_reason = None
    step_in_flight = False
    try:
        for step_index, expected in enumerate(case["steps"], 1):
            op = expected["op"]
            budget = step_budget(expected) if live else 0
            if calls + budget > remaining_calls:
                raise RuntimeError("Insufficient remaining model-call budget")
            current = request(client, "POST", "/sessions", 201)["session_id"] if expected.get("isolated") else session
            method, suffix, status = OPS[op]
            data = {"message": expected["message"]} if op == "chat" else substitute(expected.get("data", {}), values)
            log("request", case=case_id, step=step_index, op=op,
                input=expected.get("message", expected.get("data")), expected=expected)
            if op == "confirm":
                pending_cleanup.add(current)
            step_in_flight = True
            actual_status, reply = run_step(client, current, method, suffix, status, data)
            step_in_flight = False
            if actual_status != status:
                log("result", case=case_id, step=step_index, op=op, status=actual_status,
                    failed_checks=["http_status"])
                case_failed = True
                break
            trace = trace_of(reply)
            observed_calls = model_calls(trace)
            calls += observed_calls
            actual = evidence(reply, trace)
            missing_snapshot = False
            if op == "chat":
                snapshots = {}
                citations = {item["id"]: item for item in actual["citations"]
                             if isinstance(item["id"], str) and DOCUMENT_ID_PATTERN.fullmatch(item["id"])}
                for guide_id, citation in citations.items():
                    try:
                        snapshot = request(client, "GET", f"/guides/{guide_id}", 200)
                    except (httpx.HTTPError, RuntimeError, ValueError):
                        missing_snapshot = True
                        continue
                    verified = archived_guide(citation, snapshot)
                    if verified is None or any(citation[key] != verified[key] for key in ("id", "title", "text")):
                        missing_snapshot = True
                    else:
                        snapshots[guide_id] = snapshot
                if snapshots:
                    actual["citation_sources"] = snapshots
            if expected.get("same_booking"):
                actual["same_booking"] = values.get("$booking_id") is not None and (
                    (reply.get("appointment") or {}).get("id") == values["$booking_id"]
                )
            resolved = dict(expected)
            if "context" in expected:
                resolved["context"] = substitute(expected["context"], values)
            if "contains_all" in expected:
                resolved["contains_all"] = [values.get(term, term) for term in expected["contains_all"]]
            errors = checks(resolved, actual, live)
            if missing_snapshot:
                errors.append("citation_source_unverified")
            if require_stack and case_id == "H06" and op == "chat":
                errors.extend(integration_failures(trace))
            if require_stack and case_id == "H20" and not any(
                item["stage"] == "retrieve" and item.get("backend") == "mcp-stdio"
                and item.get("status") == "matched" and item.get("query_count") == 2 and item.get("reranked") is True
                for item in trace
            ):
                errors.append("mcp_rewrite_rerank")
            if require_stack and live and case_id == "H20":
                if not any(item["stage"] == "retrieve" and item.get("backend") == "mcp-stdio"
                           and item.get("status") == "matched" and item.get("model_reranked") is True for item in trace):
                    errors.append("model_assisted_mcp_rerank")
                if not any(item["stage"] == "model" and item.get("purpose") == "retrieve" and item.get("model_calls")
                           and item.get("status") == "ok" and item.get("stop_reason") == "end_turn" for item in trace):
                    errors.append("model_retrieval_plan")
            if require_stack and live and any(
                item["stage"] in {"intent", "model"} and item.get("model_calls")
                and item.get("backend") != "langchain" for item in trace
            ):
                errors.append("langchain_provider_execution")
            log("result", case=case_id, step=step_index, op=op, status=status, evidence=actual,
                sdk_attempts=observed_calls, failed_checks=errors)
            case_failed = case_failed or bool(errors)
            if observed_calls > budget:
                stop_reason = "Observed model-call limit violation"
                break
            if live and unavailable(trace):
                stop_reason = "Provider unavailable, stopping without replay"
                break
            if op == "search" and (slot := next((slot for slot in reply["slots"] if slot["remaining"] > 0), None)):
                values["$open_slot"] = slot["id"]
            elif op == "search":
                values.pop("$open_slot", None)
                if any("$open_slot" in action.get("data", {}).values() for action in case["steps"]):
                    log("case_unverified", case=case_id, reason="No free slot in the isolated fixture inventory.")
                    case_failed = None
                    break
            if op == "confirm" and reply.get("appointment"):
                values["$booking_id"] = reply["appointment"]["id"]
            if op == "cancel" and actual["appointment"] == "cancelled":
                pending_cleanup.discard(current)
    except httpx.HTTPError as error:
        stop_reason = type(error).__name__
        if step_in_flight:
            log("request_error", case=case_id, step=step_index, op=op, reason=stop_reason)
    except (KeyError, RuntimeError, ValueError) as error:
        stop_reason = str(error)
        if step_in_flight:
            log("request_error", case=case_id, step=step_index, op=op, reason=stop_reason)
    finally:
        if pending_cleanup:
            cleaned = [release_owned_booking(client, owned) for owned in pending_cleanup]
            log("cleanup", case=case_id, checked=len(cleaned), verified=sum(cleaned),
                status="ok" if all(cleaned) else "unverified")
            if not all(cleaned) and stop_reason is None:
                stop_reason = "Could not verify cleanup of an evaluation appointment"
    return case_failed, calls, stop_reason


def run(client, output, *, live, require_stack=False, suite="fixed", revision=None):
    cases, digest, chats = read_suite(suite)
    health = request(client, "GET", "/health", 200)
    if health.get("simulation") is not True or health.get("mode") != "integrated":
        raise ValueError("Use the isolated integrated hospital demo with Redis and ChromaDB.")
    provider = health.get("chat_provider", "local")
    if provider != ("deepseek" if live else "local"):
        raise ValueError("Provider does not match --live. Explicit opt-in is required for DeepSeek.")
    stack = health.get("stack") or {}
    if require_stack and (any(stack.get(key) != value for key, value in STACK.items())
                          or not stack.get("mcp_protocol_version")):
        raise ValueError("The hospital integration stack or MCP handshake is unavailable.")
    catalog = request(client, "GET", "/catalog", 200)
    today = date.fromisoformat(catalog["today"])
    base_values = {
        "$today": today.isoformat(), "$tomorrow": (today + timedelta(days=1)).isoformat(),
        "$day_after": (today + timedelta(days=2)).isoformat(),
    }
    passed, failed, calls = [], [], 0
    stop = None
    case_id = None
    with output.open("x", encoding="utf-8") as handle:
        def log(event, **detail):
            entry = {"event": event, "recorded_at": datetime.now(timezone.utc).isoformat(), **detail}
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            handle.flush()

        log("start", suite=suite, revision=revision, fixture_sha256=digest, health=health,
            require_stack=require_stack, cases=len(cases), fixture_chat_turns=chats,
            model_call_limit=MAX_MODEL_CALLS if live else 0,
            fixture_expected_max_calls=sum(step_budget(step) for case in cases for step in case["steps"]) if live else 0,
            model_calls_per_chat_limit=MAX_MODEL_CALLS_PER_CHAT if live else 0)
        try:
            for case in cases:
                case_id = case["id"]
                case_failed, used, reason = run_case(
                    client, log, case, base_values, MAX_MODEL_CALLS - calls, live=live, require_stack=require_stack,
                )
                calls += used
                if reason:
                    stop = {"case": case_id, "reason": reason}
                    break
                if case_failed is not None:
                    (failed if case_failed else passed).append(case_id)
                    log("case_complete", case=case_id, passed=not case_failed)
        except httpx.HTTPError as error:
            stop = {"case": case_id, "reason": type(error).__name__}
        except (KeyError, RuntimeError, ValueError) as error:
            stop = {"case": case_id, "reason": str(error)}

        summary = {"passed": passed, "failed": failed, "unverified": [
            case["id"] for case in cases if case["id"] not in passed + failed
        ], "model_calls_observed": calls, "stopped": stop}
        log("summary", **summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True, type=Path, help="A new UTF-8 JSONL result path")
    parser.add_argument("--live", action="store_true", help="Explicitly permit DeepSeek calls")
    parser.add_argument("--require-stack", action="store_true", help="Require actual hospital framework execution")
    parser.add_argument("--suite", choices=("fixed", "holdout"), default="fixed")
    parser.add_argument("--revision", help="Label the tested source revision for baseline comparisons")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path.")
    try:
        url = endpoint(args.base_url)
        with httpx.Client(base_url=url, timeout=30.0, trust_env=False, follow_redirects=False) as client:
            summary = run(client, args.output, live=args.live, require_stack=args.require_stack,
                          suite=args.suite, revision=args.revision)
    except (httpx.HTTPError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Evaluation could not start ({type(error).__name__}).\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["failed"] or summary["unverified"] or summary["stopped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Read-only event replay and outcome comparison. No application or provider imports."""
from .journal import Journal, digest


def replay(path, task_id):
    events = Journal(path, readonly=True).trace(task_id)
    first = events[0]
    if first["event"] != "created":
        raise ValueError("Unknown journal format")
    roles, timeline, actions, ready, approved = [], [], [], {}, set()
    provider_input = provider_output = metered = 0
    for row in events:
        event, role = row["event"], row["role"]
        if role not in roles:
            roles.append(role)
        if event in ("decision", "model_rejected"):
            choice = row["action"] if event == "decision" else row["usage"]
            if choice.get("input_tokens") is not None and choice.get("output_tokens") is not None:
                metered += 1
                provider_input += choice["input_tokens"]
                provider_output += choice["output_tokens"]
        if event == "decision":
            actions.append([role, choice["delegate"], choice["tool"], digest(choice["arguments"]),
                            digest(choice["handoff"]), digest(choice["answer"])])
        if event in ("planned", "approval_requested"):
            ready[row["key"]] = event
        if event == "approved":
            if ready.get(row["key"]) != "approval_requested":
                raise ValueError("Approval without request")
            approved.add(row["key"])
        if event == "tool_started":
            key = row["key"]
            if key not in ready or (ready[key] == "approval_requested" and key not in approved):
                raise ValueError("Dispatch without authorization")
            if digest([first["manifest"], task_id, role, row["tool"], row["arguments"]]) != key:
                raise ValueError("Tool arguments changed")
        timeline.append({k: row[k] for k in ("seq", "event", "role", "tool", "status", "attempt", "reason", "ref")
                         if k in row})
    last = events[-1]
    return {
        "application": first["application"], "version": first["version"], "input_hash": first["input_hash"],
        "roles": roles, "steps": last["steps"], "tool_calls": last["tool_calls"],
        "estimated_tokens": last["estimated_tokens"], "metered_steps": metered,
        "input_tokens": provider_input if metered else None, "output_tokens": provider_output if metered else None,
        "status": last["status"], "reason": last.get("reason"), "answer": last.get("answer"),
        "decisions_hash": digest(actions), "timeline": timeline,
    }


def compare(left, right):
    if (left["application"], left["input_hash"]) != (right["application"], right["input_hash"]):
        raise ValueError("Cannot compare different applications or inputs")
    return {k: [left[k], right[k]] for k in left if left[k] != right[k]}

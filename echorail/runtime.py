"""Single-host resumable execution. Adapters are trusted, proposed decisions are not."""
from __future__ import annotations

import json
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import asdict
from threading import Thread
from time import monotonic

from .context import build_context, estimate
from .contracts import Application, Decision, Policy, Role, Tool
from .journal import Journal, TaskBusy, digest, encode
from .models import InvalidOutput


class _Deadline(Exception):
    pass


def _bounded(seconds, fn, *args):
    """Limit waiting, never assume that a timed-out external write was cancelled."""
    if seconds <= 0:
        raise _Deadline
    outcome = Future()

    def invoke():
        try:
            outcome.set_result(fn(*args))
        except BaseException as exc:
            outcome.set_exception(exc)

    Thread(target=invoke, daemon=True).start()
    try:
        return outcome.result(timeout=seconds)
    except TimeoutError:
        if outcome.done():
            return outcome.result()  # adapter-raised timeout, as opposed to lost worker
        raise _Deadline from None


def _view(state):
    keys = ("task_id", "status", "reason", "answer", "steps", "tool_calls", "checks",
            "role", "estimated_tokens", "input_tokens", "output_tokens", "metered_steps")
    result = {k: state[k] for k in keys}
    if state["status"] == "approval":
        result["approval"] = {k: state["pending"][k] for k in ("tool", "arguments", "key")}
    return result


class Runtime:
    def __init__(self, db_path, app: Application, *, structured=True, recovery=True, after_call=None):
        self.store = Journal(db_path)
        self.app = app
        self.structured = structured
        self.recovery = recovery
        self.after_call = after_call  # local fault injector, never supplied by the model
        self.signature = digest([app.manifest(), structured, recovery])

    def start(self, task_id, facts, history=None, *, pause=False, pause_after_steps=None):
        self._check_pause(pause_after_steps)
        if not isinstance(facts, dict) or (history is not None and not isinstance(history, list)):
            raise ValueError("Expected structured facts and a list of history items")
        state = dict(task_id=task_id, manifest=self.signature, seq=0, role=self.app.role,
                     facts=json.loads(encode(facts)), history=json.loads(encode(history or [])),
                     handoff=None, decision=None, model_pending=False, steps=0, tool_calls=0, checks=0,
                     usage={}, receipts={}, results={},
                     estimated_tokens=0, input_tokens=None, output_tokens=None, metered_steps=0,
                     status="paused" if pause else "running", reason=None, pending=None, answer=None)
        with self.store.guard(task_id):
            self.store.save(state, "created", {"application": self.app.name, "version": self.app.version,
                                               "manifest": self.signature, "input_hash": digest([facts, history or []])})
            if not pause:
                _Execution(self, state).run(pause_after_steps)
            return _view(state)

    @staticmethod
    def _check_pause(value):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("Expected a positive step count")

    def resume(self, task_id, *, approve=None, approval_key=None, pause_after_steps=None):
        self._check_pause(pause_after_steps)
        if approve is not None and type(approve) is not bool:
            raise ValueError("Approval is a host boolean")
        with self.store.guard(task_id):
            self.store.trace(task_id)
            state = self.store.load(task_id)
            if state["manifest"] != self.signature:
                raise ValueError("Application or execution policy changed")
            job = _Execution(self, state)
            if state["status"] == "approval":
                if approve is None:
                    return _view(state)
                if approval_key != state["pending"]["key"]:
                    raise ValueError("Stale approval")
                if not approve:
                    job.stop("rejected", "approval_denied")
                    return _view(state)
                state["pending"]["approved"] = True
                state["status"] = "running"
                job.save("approved", key=state["pending"]["key"])
            elif state["status"] in ("running", "paused"):
                if approve is not None:
                    raise ValueError("No approval pending")
                if state["model_pending"]:
                    # An interrupted provider call might have been billed.
                    job.stop("failed", "model_interrupted")
                    return _view(state)
                state["status"] = "running"
                job.save("resumed")
            else:
                return _view(state)
            job.run(pause_after_steps)
            return _view(state)

    def inspect(self, task_id):
        self.store.trace(task_id)
        return _view(self.store.load(task_id))

    def trace(self, task_id):
        return self.store.trace(task_id)


class _Execution:
    """All mutable execution state belongs to one guarded invocation."""
    def __init__(self, runtime, state):
        self.rt, self.state = runtime, state
        self.app = runtime.app
        self.started = monotonic()
        self.deadline = self.started + self.app.policy.timeout_seconds

    def save(self, event, **data):
        self.rt.store.save(self.state, event, data)

    def stop(self, status, reason=None):
        self.state.update(status=status, reason=reason)
        self.save("stopped", reason=reason, answer=self.state["answer"])

    def meter(self, usage):
        if all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("input_tokens", "output_tokens")):
            self.state["metered_steps"] += 1
            for key in ("input_tokens", "output_tokens"):
                self.state[key] = (self.state[key] or 0) + usage[key]

    def run(self, pause_after_steps):
        s = self.state
        start_steps = s["steps"]
        while s["status"] == "running":
            role = s["role"]
            delegate = self.app.delegates.get(role)
            self.policy = delegate.policy if delegate else self.app.policy
            self.usage = s["usage"].setdefault(role, {"steps": 0, "calls": 0})
            self.deadline = min(self.deadline, self.started + self.policy.timeout_seconds)
            if s["pending"] is not None:
                self.tool()
            elif s["decision"] is not None:
                self.apply_decision()
            elif pause_after_steps and s["steps"] - start_steps >= pause_after_steps:
                s["status"] = "paused"
                self.save("paused")
            elif s["steps"] >= self.app.policy.max_steps or self.usage["steps"] >= self.policy.max_steps:
                self.stop("failed", "step_budget")
            else:
                self.decide(delegate)

    def decide(self, delegate):
        s = self.state
        facts = s["facts"] if not delegate else {k: s["facts"][k] for k in delegate.fact_keys if k in s["facts"]}
        results = {name: self.rt.store.result(s["task_id"], s["role"], ref)
                   for name, ref in s["results"].get(s["role"], {}).items()}
        try:
            ctx = build_context(facts, s["history"], results, self.policy.context_budget,
                                structured=self.rt.structured, role=s["role"], handoff=s["handoff"])
        except ValueError:
            return self.stop("failed", "context_budget")
        s["steps"] += 1
        self.usage["steps"] += 1
        s["estimated_tokens"] += estimate(ctx)
        s["model_pending"] = True
        self.save("model_started", context_hash=digest(ctx), estimated_input=estimate(ctx))
        try:
            model = delegate.model if delegate else self.app.model
            choice = _bounded(self.deadline - monotonic(), model, ctx)
        except (TimeoutError, _Deadline):
            return self.stop("failed", "timeout")
        except InvalidOutput as error:
            self.meter(error.usage)
            self.save("model_rejected", reason=error.reason, usage=error.usage)
            return self.stop("failed", error.reason)
        except Exception:
            return self.stop("failed", "model_error")
        s["model_pending"] = False
        try:
            if not isinstance(choice, Decision):
                raise ValueError
            choice.validate()
            action = json.loads(encode(asdict(choice)))
        except (TypeError, ValueError):
            return self.stop("failed", "invalid_decision")
        self.meter(action)
        s["estimated_tokens"] += estimate({k: v for k, v in action.items() if v is not None and v != {}
                                           and k not in ("input_tokens", "output_tokens")})
        s["decision"] = action
        self.save("decision", action=action)

    def apply_decision(self):
        # A restart here must consume the saved decision, not ask the model again.
        s = self.state
        action, s["decision"] = s["decision"], None
        if action["answer"] is not None:
            s["answer"] = action["answer"]
            return self.stop("completed")
        if action["delegate"]:
            if s["role"] != self.app.role or action["delegate"] not in self.app.delegates:
                return self.stop("failed", "role_denied")
            s.update(role=action["delegate"], handoff=action["handoff"])
            return self.save("handoff", from_role=self.app.role)
        name, args = action["tool"], action["arguments"]
        if name not in self.policy.allowed_tools:
            return self.stop("failed", "tool_denied")
        tool = self.app.tools[name]
        if not tool.accepts(deepcopy(args), deepcopy(s["facts"])):
            return self.stop("failed", "invalid_arguments")
        key = digest([s["manifest"], s["task_id"], s["role"], name, args])
        if key in s["receipts"] and (self.policy.duplicate_detection or tool.write):
            return self.record("cache_hit", name, key, s["receipts"][key])
        if self.exhausted():
            return self.stop("failed", "tool_budget")
        need = name in self.policy.approval_required
        s["pending"] = dict(tool=name, arguments=args, key=key, approved=not need, attempts=0, inflight=False)
        if need:
            s["status"] = "approval"
        self.save("approval_requested" if need else "planned", tool=name, key=key)

    def exhausted(self):
        return (self.state["tool_calls"] >= self.app.policy.max_tool_calls
                or self.usage["calls"] >= self.policy.max_tool_calls)

    def record(self, event, name, key, ref, result=None):
        s = self.state
        s["receipts"][key] = ref
        latest = s["results"].setdefault(s["role"], {})
        latest.pop(name, None)
        latest[name] = ref
        s["pending"] = None
        self.rt.store.save(s, event, {"tool": name, "key": key, "ref": ref}, result)

    def receipt(self, event, result, tool):
        pending = self.state["pending"]
        try:
            if not isinstance(result, dict) or "_result_sha256" in result:
                raise ValueError
            ref = digest(result)
        except (TypeError, ValueError):
            return self.stop("uncertain" if tool.write else "failed", "invalid_result")
        self.record(event, pending["tool"], pending["key"], ref, result)

    def recover(self, p, tool):
        if not self.rt.recovery:
            return self.stop("failed", "recovery_disabled")
        if tool.write:
            if tool.reconcile is None:
                return self.stop("uncertain", "missing_reconciliation")
            self.state["checks"] += 1
            self.save("checking", tool=p["tool"], key=p["key"])
            try:
                known = _bounded(self.deadline - monotonic(), tool.reconcile, deepcopy(p["arguments"]), p["key"])
            except Exception:
                return self.stop("uncertain", "unverified_write")
            if known is not None:
                return self.receipt("reconciled", known, tool)
        if p["attempts"] > self.policy.max_retries:
            return self.stop("failed", "retry_budget")
        p["inflight"] = False
        self.save("retry", tool=p["tool"], key=p["key"])

    def tool(self):
        s = self.state
        p = s["pending"]
        name, key = p["tool"], p["key"]
        tool = self.app.tools[name]
        if not p["approved"] or name not in self.policy.allowed_tools:
            return self.stop("failed", "tool_denied")
        if not tool.accepts(deepcopy(p["arguments"]), deepcopy(s["facts"])):
            return self.stop("uncertain" if tool.write and p["inflight"] else "failed", "invalid_arguments")
        if p["inflight"]:
            return self.recover(p, tool)
        if self.exhausted():
            return self.stop("failed", "tool_budget")
        if monotonic() >= self.deadline:
            return self.stop("failed", "timeout")
        s["tool_calls"] += 1
        self.usage["calls"] += 1
        p["attempts"] += 1
        p["inflight"] = True
        self.save("tool_started", tool=name, arguments=p["arguments"], key=key, attempt=p["attempts"])
        try:
            result = _bounded(self.deadline - monotonic(), tool.call, deepcopy(p["arguments"]), key)
        except _Deadline:
            return self.stop("uncertain" if tool.write else "failed", "timeout")
        except TimeoutError:
            self.save("tool_timeout", tool=name, key=key)
            return  # next iteration must check the in-flight receipt
        except Exception:
            return self.stop("uncertain" if tool.write else "failed", "tool_error")
        if self.rt.after_call:
            self.rt.after_call(name, deepcopy(result))
        self.receipt("tool_result", result, tool)

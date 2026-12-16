"""Local, explicitly selected billing fixture. Never forwards tasks to an LLM."""
import os
import sqlite3
from pathlib import Path
from time import monotonic

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from api.workflow_chat import require_local
from echorail.applications import support
from echorail.journal import TaskBusy, digest
from echorail.runtime import Runtime


def _answer(value):
    if not value["ok"]:
        return {"order_required": "请提供一个明确的模拟订单号。",
                "not_found": "当前模拟用户没有这笔订单。",
                "incomplete_evidence": "核对依据不完整，无法判断扣款情况。"}[value["reason"]]
    review = "需要进一步复核。" if value["review_required"] else "本次未发现需要复核的差异。"
    return f'模拟订单 {value["order_id"]} 查到 {value["transaction_count"]} 条交易记录。{review}未执行退款。'


async def run_billing(req, client):
    require_local(client)
    directory = os.getenv("ECHORAIL_DIR", "").strip()
    if not directory:
        raise HTTPException(503, "未启用本地模拟账单核对。")
    if (req.workflow is not None or req.user_id != "demo-user" or not req.conv_id
            or len(req.conv_id) > 128 or not 1 <= len(req.message) <= 500):
        raise HTTPException(422, "仅支持独立的 demo-user 模拟会话，请提供会话编号和模拟账单信息。")

    def execute():
        start = monotonic()
        task = digest(["support", req.user_id, req.conv_id, str(req.rail_task_id)])
        facts = {"user_id": req.user_id, "message": req.message}
        try:
            runtime = Runtime(Path(directory) / "rail-support.sqlite3", support())
            try:
                events = runtime.trace(task)
            except KeyError:
                outcome = runtime.start(task, facts)
            else:
                if events[0]["input_hash"] != digest([facts, []]):
                    raise HTTPException(409, "任务编号已用于其他输入。")
                outcome = runtime.resume(task)
            if outcome["status"] != "completed":
                raise HTTPException(503, "本次模拟核对未完成。")
            events = runtime.trace(task)
        except TaskBusy:
            raise HTTPException(409, "任务正在执行。") from None
        except (sqlite3.Error, OSError, ValueError):
            raise HTTPException(503, "本地任务记录暂不可用。") from None
        answer = outcome["answer"]
        roles = list(dict.fromkeys(e["role"] for e in events if e["event"] == "model_started"))
        return {
            "request_id": str(req.rail_task_id), "conv_id": req.conv_id, "response": _answer(answer),
            "intent": "billing_check", "intent_group": "billing", "agent_type": roles[-1],
            "primary_agent": roles[0], "supporting_agents": roles[1:], "agent_types": roles,
            "tools_used": [e["tool"] for e in events if e["event"] == "tool_started"],
            "routing_reason": "explicit_simulated_billing", "protocol_status": "echorail",
            "escalated": False, "latency_ms": round((monotonic() - start) * 1000, 2),
            "workflow": {"simulation": True, "status": outcome["status"], "answer": answer,
                         "steps": outcome["steps"], "tool_calls": outcome["tool_calls"]},
        }

    return await run_in_threadpool(execute)

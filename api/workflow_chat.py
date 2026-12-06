"""Opt-in /chat bridge. Importing this module does not require LangGraph."""
import os
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool


class WorkflowChatInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: Literal['start', 'message', 'status', 'retry']
    task_id: UUID
    request_id: str = Field(min_length=1, max_length=128)
    revision: Optional[int] = Field(default=None, ge=1)
    interrupt_id: Optional[str] = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode='after')
    def require_resume_cursor(self):
        if self.action in ('message', 'retry') and (self.revision is None or not self.interrupt_id):
            raise ValueError('message/retry requires revision and interrupt_id from the task response')
        return self


class WorkflowReviewInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    user_id: str = Field(min_length=1, max_length=128)
    conv_id: str = Field(min_length=1, max_length=128)
    request_id: str = Field(min_length=1, max_length=128)
    revision: int = Field(ge=1)
    interrupt_id: str = Field(min_length=1, max_length=128)
    decision: Literal['continue', 'stop']
    reviewer: str = Field(min_length=1, max_length=128)


@asynccontextmanager
async def workflow_chat_context():
    directory = os.getenv('ECHOMIND_CHAT_WORKFLOW_DIR', '').strip()
    if not directory:
        yield None
        return
    from workflows.after_sales import AfterSalesWorkflow
    service = await run_in_threadpool(AfterSalesWorkflow, directory)
    try:
        yield service
    finally:
        await run_in_threadpool(service.close)


def require_local(client):
    if client is None or client.host not in ('127.0.0.1', '::1', 'testclient'):
        raise HTTPException(403, '模拟任务仅允许本机访问；不得通过代理对外暴露')


FIELD_LABELS = {
    'order_id': '订单号', 'amount': '支付金额', 'payment_channel': '支付渠道',
    'payment_date': '支付日期', 'purchase_date': '购买日期', 'unknown_date': '日期类型',
    'date': '日期', 'payment_date_requires_absolute_valid_date': '有效的绝对支付日期',
}


def workflow_text(result):
    if result.get('response'):
        return result['response']
    pause = result.get('pause') or {}
    kind = pause.get('kind')
    lines = ['当前是模拟售后核验，不执行真实退款。']
    if kind == 'fields':
        labels = ('order_id', 'amount', 'payment_channel')
        facts = []
        fields = result.get('field_view', {}).get('fields', {})
        dates = result.get('field_view', {}).get('date_fields', {})
        for key, value in {**{k: fields[k] for k in labels if k in fields}, **dates}.items():
            if value.get('status') == 'provided':
                facts.append(FIELD_LABELS.get(key, key) + '：' + '、'.join(str(v['value']) for v in value['values']))
        if facts:
            lines.append('你已提供：' + '；'.join(facts) + '。')
        if pause.get('missing'):
            lines.append('还需补充：' + '、'.join(FIELD_LABELS.get(k, k) for k in pause['missing']) + '。')
        if pause.get('conflicts'):
            lines.append('请澄清：' + '、'.join(FIELD_LABELS.get(k, k) for k in pause['conflicts']) + '。')
        lines.append('已提供不代表业务已核验；购买日期不能替代支付日期。')
    elif kind == 'review':
        lines.append('模拟查询已完成，任务正在等待独立的模拟复核；聊天消息不会作为审批。')
    elif kind == 'retry':
        lines.append('模拟工具失败于 ' + pause.get('error', {}).get('node', '未知节点') + '，未自动重试。请使用显式重试操作。')
    else:
        lines.append('请查看任务状态；不能据此认定退款已获批。')
    return '\n'.join(lines)


async def dispatch_workflow_chat(service, req, client):
    require_local(client)
    if service is None:
        raise HTTPException(503, '模拟任务未启用：需配置独立 ECHOMIND_CHAT_WORKFLOW_DIR 并安装可选依赖')
    if not req.conv_id or not req.conv_id.strip():
        raise HTTPException(422, '任务请求必须显式提供 conv_id，以便隔离和安全重发')
    if not req.user_id.strip():
        raise HTTPException(422, '任务请求必须提供 user_id')
    task = req.workflow
    t0 = time.monotonic()
    from workflows.after_sales import TaskNotFound, WorkflowConflict
    def execute():
        try:
            if task.action == 'start':
                if not req.message.strip() or len(req.message) > 10000:
                    raise ValueError('任务消息长度须为1至10000字符')
                result = service.start(task_id=str(task.task_id), user_id=req.user_id,
                    conv_id=req.conv_id, request_id=task.request_id, message=req.message)
            elif task.action == 'status':
                result = service.get(str(task.task_id), req.user_id, req.conv_id)
            else:
                if len(req.message) > 10000:
                    raise ValueError('任务消息不可超过10000字符')
                # The action, not the natural-language text, determines the gate.
                result = service.resume(task_id=str(task.task_id), user_id=req.user_id,
                    conv_id=req.conv_id, request_id=task.request_id, revision=task.revision,
                    interrupt_id=task.interrupt_id, action='fields' if task.action == 'message' else 'retry',
                    message=req.message if task.action == 'message' else '')
        except TaskNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except WorkflowConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        result = {**result, 'task_complete': result['status'] in ('completed', 'stopped'),
                  'storage_scope': 'isolated_workflow', 'approval_via_chat': False}
        return {
            'conv_id': req.conv_id, 'request_id': task.request_id, 'response': workflow_text(result),
            'intent': 'other', 'intent_group': 'workflow_demo', 'agent_type': 'workflow_demo',
            'agent_types': [], 'primary_agent': '', 'supporting_agents': [], 'tools_used': [],
            'routing_reason': 'explicit_after_sales_demo', 'routing_confidence': 1.0,
            'escalated': False, 'latency_ms': round((time.monotonic() - t0) * 1000, 1),
            'knowledge_used': False, 'entities': {}, 'intent_confidence': 0.0,
            'intent_source_scores': {}, 'protocol_status': 'workflow_demo',
            'response_complete': True, 'truncated': False, 'stop_reason': None,
            'generation_details': [], 'workflow': result,
        }
    # Entire synchronous graph/checkpointer operation is off the API event loop.
    return await run_in_threadpool(execute)


async def dispatch_workflow_review(service, task_id, body, client):
    require_local(client)
    if service is None:
        raise HTTPException(503, '模拟任务未启用')
    from workflows.after_sales import TaskNotFound, WorkflowConflict
    def execute():
        try:
            return service.resume(task_id=str(task_id), action='review', **body.model_dump())
        except TaskNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except WorkflowConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    return await run_in_threadpool(execute)

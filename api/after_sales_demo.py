"""Local-only opt-in demo API; never imports api.main or loads .env."""
import os
from contextlib import asynccontextmanager
from typing import Literal, Optional
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from workflows.after_sales import AfterSalesWorkflow, TaskNotFound, WorkflowConflict


class StartInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    task_id: UUID
    user_id: str = Field(min_length=1, max_length=128)
    conv_id: str = Field(min_length=1, max_length=128)
    request_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=10000)


class ResumeInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    user_id: str = Field(min_length=1, max_length=128)
    conv_id: str = Field(min_length=1, max_length=128)
    request_id: str = Field(min_length=1, max_length=128)
    revision: int = Field(ge=1)
    interrupt_id: str = Field(min_length=1, max_length=128)
    action: Literal['fields', 'review', 'retry']
    message: str = Field(default='', max_length=10000)
    decision: Literal['', 'continue', 'stop'] = ''
    reviewer: str = Field(default='', max_length=128)


def create_app(directory=None, business=None):
    selected = directory or os.getenv('ECHOMIND_WORKFLOW_DEMO_DIR')
    if not selected:
        raise RuntimeError('Set ECHOMIND_WORKFLOW_DEMO_DIR to a dedicated new demo directory')

    @asynccontextmanager
    async def lifespan(app):
        app.state.workflow = AfterSalesWorkflow(selected, business)
        try:
            yield
        finally:
            app.state.workflow.close()

    app = FastAPI(title='EchoMind 模拟售后核验（非业务服务）', lifespan=lifespan)

    @app.middleware('http')
    async def local_only(request: Request, call_next):
        # This demo has no authentication. Do not expose human-review endpoints.
        if request.client and request.client.host not in ('127.0.0.1', '::1', 'testclient'):
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=403, content={'detail':'Local demo only'})
        return await call_next(request)

    def invoke(fn, **kwargs):
        try:
            return fn(**kwargs)
        except TaskNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except WorkflowConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get('/health')
    def health():
        return {'simulation': True, 'model_calls': 0, 'fixture_version': app.state.workflow.business.version}

    @app.post('/tasks')
    def start(body: StartInput):
        return invoke(app.state.workflow.start, **{**body.model_dump(), 'task_id':str(body.task_id)})

    @app.get('/tasks/{task_id}')
    def get(task_id: UUID, user_id: str, conv_id: str):
        return invoke(app.state.workflow.get, task_id=str(task_id), user_id=user_id, conv_id=conv_id)

    @app.post('/tasks/{task_id}/resume')
    def resume(task_id: UUID, body: ResumeInput):
        return invoke(app.state.workflow.resume, task_id=str(task_id), **body.model_dump())

    return app

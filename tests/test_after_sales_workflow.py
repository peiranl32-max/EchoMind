"""Actual LangGraph/SQLite/API tests; no provider calls or business database."""
import json
import os
import subprocess
import sys
import uuid

import pytest
from fastapi.testclient import TestClient

from api.after_sales_demo import create_app
from workflows.after_sales import AfterSalesWorkflow, TaskNotFound, WorkflowConflict
from workflows.mock_business import MockBusiness


FULL = '订单号是 #DEMO1001。支付金额是99元，支付渠道是支付宝；支付日期是2026-11-01。'
SINGLE = '订单号是 #DEMO2001。支付金额是50元，支付渠道是微信；支付日期是2026-11-02。'


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import httpx
    def blocked(*args, **kwargs):
        raise AssertionError('External HTTP is forbidden in workflow tests')
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', blocked)


@pytest.fixture
def service(tmp_path):
    instance = AfterSalesWorkflow(tmp_path / 'demo')
    yield instance
    instance.close()


def start(service, message=FULL, **overrides):
    args = dict(task_id=str(uuid.uuid4()), user_id='demo-user', conv_id='c1', request_id='start', message=message)
    args.update(overrides)
    return service.start(**args)


def resume(service, result, action=None, **kwargs):
    return service.resume(task_id=result['task_id'], user_id='demo-user', conv_id='c1',
        request_id=kwargs.pop('request_id', str(uuid.uuid4())), revision=result['revision'],
        interrupt_id=result['pause']['id'], action=action or result['pause']['kind'], **kwargs)


def test_original_m01_three_turns_and_fourth_preserve_fields(service):
    result = start(service, '我想申请退款，需要提供什么信息？')
    result = resume(service, result, message='订单号是 #EM4001。')
    result = resume(service, result, message='支付金额是 99 元，支付渠道是支付宝；请总结这笔订单退款还需要核验什么。')
    assert result['pause']['missing'] == ['payment_date']
    result = resume(service, result, message='我前面提供了哪些信息，现在还缺什么？')
    assert result['pause']['missing'] == ['payment_date']
    fields = result['field_view']['fields']
    assert fields['order_id']['values'] == [{'value':'EM4001','source_turns':[2]}]
    assert fields['amount']['values'] == [{'value':'99 CNY','source_turns':[3]}]
    assert fields['payment_channel']['values'] == [{'value':'支付宝','source_turns':[3]}]
    assert result['tool_attempts'] == []
    assert not result['field_view']['business_verified']


@pytest.mark.parametrize('text',[
    '订单号是 #DEMO1001。支付金额是99元，支付渠道是支付宝；购买日期是2026-11-01。',
    '你前面说“订单号是 #DEMO1001，支付金额99元，支付宝，支付日期2026-11-01”。',
])
def test_date_types_and_quotes_do_not_fill_payment_fact(service, text):
    result = start(service, text)
    assert 'payment_date' in result['pause']['missing']
    assert not result['tool_attempts']


def test_unknown_date_type_in_separate_turn_is_not_payment_date(service):
    result = start(service, '订单号是 #DEMO1001。支付金额是99元，支付渠道是支付宝。')
    result = resume(service, result, message='日期是2026-11-01。')
    assert result['field_view']['date_fields']['unknown_date']['status'] == 'provided'
    assert 'payment_date' in result['pause']['missing']
    assert not result['tool_attempts']


@pytest.mark.parametrize('day',['昨天','2026-02-30'])
def test_payment_requires_valid_absolute_date(service, day):
    result = start(service, FULL.replace('2026-11-01',day))
    assert 'payment_date_requires_absolute_valid_date' in result['pause']['conflicts']
    assert not result['tool_attempts']


def test_multiple_orders_and_conflict_require_explicit_correction(service):
    result = start(service, '订单 #DEMO1001 和 #DEMO2001，支付99元，支付宝。')
    assert 'order_id' in result['pause']['conflicts']
    assert not result['tool_attempts']
    result = resume(service, result, message='只处理订单 #DEMO1001。支付金额是99元，支付渠道是支付宝；支付日期是2026-11-01。')
    assert result['pause']['kind'] == 'review'


def test_single_transaction_finishes_without_review(service):
    result = start(service, SINGLE)
    assert result['status'] == 'completed' and result['pause'] is None
    assert len(result['tool_attempts']) == 2
    assert result['model_calls'] == 0 and not result['refund_executed']
    assert '不代表真实订单核验' in result['response']


def test_same_order_two_transactions_wait_for_review(service):
    result = start(service)
    assert result['pause']['kind'] == 'review'
    tx = result['transaction_observation']['transactions']
    assert len(tx) == 2 and {row['order_id'] for row in tx} == {'DEMO1001'}
    assert result['field_view']['business_verified'] is False
    done = resume(service, result, decision='continue', reviewer='demo-reviewer')
    assert done['status'] == 'completed'
    assert not done['review']['refund_approved']
    assert '多笔交易不直接证明重复扣款' in done['response']
    assert len(done['tool_attempts']) == 3


def test_user_claim_and_mock_observation_remain_separate_on_mismatch(service):
    result = start(service, FULL.replace('99元', '100元'))
    assert result['pause']['mismatches'] == ['amount']
    assert result['field_view']['fields']['amount']['values'][0]['value'] == '100 CNY'
    assert result['order_observation']['record']['amount'] == '99 CNY'
    assert not result['field_view']['business_verified']


def test_review_stop_and_repeated_request_do_not_execute_again(service):
    result = start(service)
    args = dict(task_id=result['task_id'],user_id='demo-user',conv_id='c1',request_id='review1',
                revision=result['revision'],interrupt_id=result['pause']['id'],action='review',decision='stop',reviewer='r')
    done = service.resume(**args)
    assert done['status'] == 'stopped'
    assert service.resume(**args) == done
    assert len(service.get(result['task_id'],'demo-user','c1')['tool_attempts']) == 3
    with pytest.raises(WorkflowConflict):
        service.resume(**{**args,'decision':'continue'})


def test_repeated_start_stale_revision_and_wrong_action(service):
    task_id = str(uuid.uuid4())
    result = start(service, task_id=task_id)
    assert start(service, task_id=task_id) == result
    with pytest.raises(WorkflowConflict):
        resume(service,result,action='fields',message='切换订单 #DEMO2001')
    with pytest.raises(ValueError):
        resume(service,result,decision='refund_approved',reviewer='r')
    done = resume(service,result,decision='continue',reviewer='r')
    with pytest.raises(WorkflowConflict):
        resume(service,result,decision='continue',reviewer='r')
    assert done['revision'] == 2


def test_users_conversations_and_tasks_are_isolated(service):
    a = start(service,'订单号是 #DEMO1001。')
    b = start(service,'支付金额是99元。',conv_id='c2')
    c = start(service,'支付渠道是支付宝。',user_id='other-user')
    assert 'order_id' in b['pause']['missing']
    assert 'order_id' in c['pause']['missing']
    for user, conv in [('other-user','c1'),('demo-user','c2')]:
        with pytest.raises(TaskNotFound):
            service.get(a['task_id'],user,conv)


def test_fixture_queries_are_owner_scoped(service):
    result = start(service,user_id='another-user')
    assert result['status'] == 'completed'
    assert result['order_observation'] == {'simulation':True,'found':False}
    assert result['transaction_observation'] == {}


def test_restart_preserves_checkpoint_and_avoids_query_reexecution(tmp_path):
    directory=tmp_path/'demo'
    service=AfterSalesWorkflow(directory)
    result=start(service)
    service.close()
    restored=AfterSalesWorkflow(directory)
    try:
        assert restored.get(result['task_id'],'demo-user','c1') == result
        done=resume(restored,result,decision='continue',reviewer='r')
        assert [t['node'] for t in done['tool_attempts']] == ['lookup_order','lookup_transactions','record_mock_review']
    finally:
        restored.close()


def test_failed_tool_waits_and_retry_only_runs_failed_node(tmp_path):
    class Flaky(MockBusiness):
        def __init__(self): self.calls=0
        def lookup_transactions(self,*args):
            self.calls+=1
            if self.calls == 1: raise TimeoutError('fake timeout')
            return super().lookup_transactions(*args)
    business=Flaky()
    service=AfterSalesWorkflow(tmp_path/'demo',business)
    try:
        result=start(service)
        assert result['status']=='tool_error' and result['pause']['kind']=='retry'
        assert business.calls==1
        assert result['error']['node']=='lookup_transactions'
        result=resume(service,result)
        assert result['pause']['kind']=='review'
        assert business.calls==2
        assert [t['node'] for t in result['tool_attempts']].count('lookup_order')==1
    finally: service.close()


def test_crash_after_review_checkpoint_before_receipt_recovers_once(tmp_path,monkeypatch):
    directory=tmp_path/'demo'
    service=AfterSalesWorkflow(directory)
    result=start(service)
    args=dict(task_id=result['task_id'],user_id='demo-user',conv_id='c1',request_id='review-crash',
              revision=1,interrupt_id=result['pause']['id'],action='review',decision='continue',reviewer='r')
    def crash(*args): raise RuntimeError('simulated crash after checkpoint')
    monkeypatch.setattr(service,'_commit_response',crash)
    with pytest.raises(RuntimeError): service.resume(**args)
    service.close()
    restored=AfterSalesWorkflow(directory)
    try:
        done=restored.resume(**args)
        assert done['status']=='completed'
        assert done['revision']==2
        assert len(done['tool_attempts'])==3
        assert restored.resume(**args)==done
    finally: restored.close()


def test_crash_after_tool_receipt_before_node_checkpoint_reuses_receipt(tmp_path,monkeypatch):
    directory=tmp_path/'demo'
    service=AfterSalesWorkflow(directory)
    task_id=str(uuid.uuid4())
    args=dict(task_id=task_id,user_id='demo-user',conv_id='c1',request_id='start-crash',message=FULL)
    original=service._tool
    def crash_after_commit(state,node,*args):
        value=original(state,node,*args)
        if node=='lookup_order':
            raise SystemExit('simulated process interruption after durable mock receipt')
        return value
    monkeypatch.setattr(service,'_tool',crash_after_commit)
    with pytest.raises(SystemExit): service.start(**args)
    service.close()
    restored=AfterSalesWorkflow(directory)
    try:
        result=restored.start(**args)
        assert result['pause']['kind']=='review'
        assert [row['node'] for row in result['tool_attempts']]==['lookup_order','lookup_transactions']
        assert restored.start(**args)==result
    finally: restored.close()


def test_actual_process_restart_resumes_waiting_fields(tmp_path):
    directory=tmp_path/'process-demo'
    task_id=str(uuid.uuid4())
    code='''
import json, os
from workflows.after_sales import AfterSalesWorkflow
s=AfterSalesWorkflow(DIRECTORY)
r=s.start(task_id=TASK_ID,user_id='demo-user',conv_id='c1',request_id='s',message='订单号是 #DEMO2001。')
print(json.dumps(r,ensure_ascii=False),flush=True)
os._exit(0)
'''.replace('DIRECTORY',repr(str(directory))).replace('TASK_ID',repr(task_id))
    child=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,check=True,timeout=30)
    result=json.loads(child.stdout)
    restored=AfterSalesWorkflow(directory)
    try:
        assert restored.get(task_id,'demo-user','c1')['field_view']==result['field_view']
        done=resume(restored,result,message='支付金额是50元，支付渠道是微信，支付日期是2026-11-02。')
        assert done['status']=='completed'
    finally: restored.close()


def test_storage_guard_and_single_process_lock(tmp_path):
    existing=tmp_path/'existing';existing.mkdir();(existing/'business.db').write_text('untouched')
    with pytest.raises(ValueError): AfterSalesWorkflow(existing)
    service=AfterSalesWorkflow(tmp_path/'demo')
    try:
        with pytest.raises(WorkflowConflict): AfterSalesWorkflow(tmp_path/'demo')
    finally: service.close()
    assert (existing/'business.db').read_text()=='untouched'


def test_demo_api_real_lifespan_resume_restart_and_identity(tmp_path):
    directory=tmp_path/'api-demo'
    task_id=str(uuid.uuid4())
    with TestClient(create_app(directory)) as client:
        assert client.get('/health').json()['model_calls']==0
        first=client.post('/tasks',json=dict(task_id=task_id,user_id='demo-user',conv_id='c1',request_id='s',message=FULL))
        assert first.status_code==200,first.text
        result=first.json()
        assert client.get(f'/tasks/{task_id}',params={'user_id':'other','conv_id':'c1'}).status_code==404
    with TestClient(create_app(directory)) as client:
        got=client.get(f'/tasks/{task_id}',params={'user_id':'demo-user','conv_id':'c1'}).json()
        assert got==result
        body=dict(user_id='demo-user',conv_id='c1',request_id='r',revision=1,
                  interrupt_id=result['pause']['id'],action='review',decision='continue',reviewer='r')
        done=client.post(f'/tasks/{task_id}/resume',json=body)
        assert done.status_code==200,done.text
        assert done.json()['status']=='completed'
        assert client.post(f'/tasks/{task_id}/resume',json=body).json()==done.json()
        body['request_id']='stale'
        assert client.post(f'/tasks/{task_id}/resume',json=body).status_code==409


def test_demo_requires_explicit_storage(monkeypatch):
    monkeypatch.delenv('ECHOMIND_WORKFLOW_DEMO_DIR',raising=False)
    with pytest.raises(RuntimeError,match='ECHOMIND_WORKFLOW_DEMO_DIR'): create_app()


def test_demo_rejects_remote_client_before_running_task(tmp_path):
    import asyncio
    import httpx
    app=create_app(tmp_path/'demo')
    async def send():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app,client=('203.0.113.10',1234)),base_url='http://local') as client:
            response=await client.get('/health')
            assert response.status_code==403
    asyncio.run(send())
    assert not (tmp_path/'demo').exists()


def test_concurrent_resumes_accept_only_one_revision(service):
    from concurrent.futures import ThreadPoolExecutor
    first=start(service,'我想核验订单信息。')
    def submit(order):
        try:
            resume(service,first,message=f'订单号是 #{order}。')
            return 'accepted'
        except WorkflowConflict:
            return 'conflict'
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(submit,['DEMO1001','DEMO2001']))
    assert sorted(results)==['accepted','conflict']
    snapshot=service.graph.get_state(service._config(first['task_id']))
    assert len(snapshot.values['messages'])==2

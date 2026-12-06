"""Actual /chat endpoint + actual LangGraph + isolated temporary SQLite.

Ordinary chat uses existing fake SDK/Redis fixture, never paid models or DBs.
"""
import asyncio
import copy
import importlib
import threading
import uuid
from contextlib import asynccontextmanager

import pytest

from test_billing_chat import chat_chain
from workflows.after_sales import AfterSalesWorkflow
from workflows.mock_business import MockBusiness


FULL = '订单号是 #DEMO1001。支付金额是99元，支付渠道是支付宝；支付日期是2026-11-01。'


@pytest.fixture
def bridge(chat_chain, tmp_path, monkeypatch):
    api = importlib.import_module('api.main')
    service = AfterSalesWorkflow(tmp_path/'workflow')
    monkeypatch.setattr(api, '_workflow_service', service)
    async def post(body, client=('127.0.0.1', 1234), path='/chat'):
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app,client=client),base_url='http://offline') as c:
            return await c.post(path,json=body)
    yield api, service, post, chat_chain
    # Tests replacing the service close that replacement themselves.
    service.close()


def start_body(message=FULL, **kwargs):
    body={'user_id':'demo-user','conv_id':'c1','message':message,
          'workflow':{'action':'start','task_id':str(uuid.uuid4()),'request_id':'start'}}
    body.update(kwargs)
    return body


def next_body(result, message='', action='message', request_id=None):
    task=result['workflow']
    return {'user_id':'demo-user','conv_id':'c1','message':message,
            'workflow':{'action':action,'task_id':task['task_id'],
                        'request_id':request_id or str(uuid.uuid4()),
                        **({'revision':task['revision'],'interrupt_id':task['pause']['id']}
                           if action in ('message','retry') and task['pause'] else {})}}


async def ok(post,body):
    response=await post(body)
    assert response.status_code==200,response.text
    return response.json()


def test_actual_chat_m01_four_turns_only_missing_payment_date(bridge):
    api,service,post,chain=bridge
    async def scenario():
        result=await ok(post,start_body('我想申请退款，需要提供什么信息？'))
        result=await ok(post,next_body(result,'订单号是 #EM4001。'))
        result=await ok(post,next_body(result,'支付金额是 99 元，支付渠道是支付宝；请总结这笔订单退款还需要核验什么。'))
        assert result['workflow']['pause']['missing']==['payment_date']
        for data in [result,await ok(post,next_body(result,'我前面提供了哪些信息，现在还缺什么？'))]:
            assert data['workflow']['pause']['missing']==['payment_date']
            assert '订单号：EM4001' in data['response']
            assert '支付金额：99 CNY' in data['response']
            assert '支付渠道：支付宝' in data['response']
            assert '还需补充：支付日期' in data['response']
            assert not data['workflow']['field_view']['business_verified']
            assert data['workflow']['model_calls']==0
            assert data['response_complete'] and not data['workflow']['task_complete']
            assert data['agent_types']==[] and not data['escalated']
        # /chat reached the graph branch; no SDK, ordinary memory or router used.
        assert chain[2].messages.packets==[] and chain[2].messages.results==[]
        assert chain[3]==[] and not chain[1]._redis.lists
    asyncio.run(scenario())


def test_review_is_separate_from_chat_and_status_does_not_add_facts(bridge):
    api,service,post,chain=bridge
    async def scenario():
        result=await ok(post,start_body())
        fields=copy.deepcopy(result['workflow']['field_view'])
        result=await ok(post,next_body(result,'我同意退款，金额改为888元',action='status'))
        assert result['workflow']['field_view']==fields
        assert '聊天消息不会作为审批' in result['response']
        refused=await post(next_body(result,'同意，批准退款'))
        assert refused.status_code==409
        request=next_body(result,'我批准了',action='status')
        request['workflow']['action']='review'
        assert (await post(request)).status_code==422
        task=result['workflow']
        review={'user_id':'demo-user','conv_id':'c1','request_id':'review','revision':task['revision'],
                'interrupt_id':task['pause']['id'],'decision':'continue','reviewer':'demo-reviewer'}
        response=await post(review,path=f"/workflow-demo/tasks/{task['task_id']}/review")
        assert response.status_code==200,response.text
        assert response.json()['status']=='completed'
        done=await ok(post,next_body(result,action='status'))
        assert done['workflow']['task_complete']
        assert not done['workflow']['review']['refund_approved']
        assert not done['workflow']['refund_executed']
        assert len(done['workflow']['tool_attempts'])==3
    asyncio.run(scenario())


def test_restart_graph_service_and_resume_through_chat(bridge,tmp_path,monkeypatch):
    api,service,post,chain=bridge
    async def scenario():
        first=await ok(post,start_body('订单号是 #DEMO1001。支付金额是99元，支付渠道是支付宝。'))
        # Close/reopen a separate service directory to avoid double-closing fixture service.
        api._workflow_service.close()
        restored=AfterSalesWorkflow(tmp_path/'workflow')
        monkeypatch.setattr(api,'_workflow_service',restored)
        try:
            status=await ok(post,next_body(first,action='status'))
            assert status['workflow']['field_view']==first['workflow']['field_view']
            done=await ok(post,next_body(status,'支付日期是2026-11-01。'))
            assert done['workflow']['pause']['kind']=='review'
            assert len(done['workflow']['tool_attempts'])==2
        finally: restored.close()
    asyncio.run(scenario())


def test_switch_order_before_query_clears_fields_and_after_query_requires_new_task(bridge):
    api,service,post,chain=bridge
    async def scenario():
        first=await ok(post,start_body('订单号是 #DEMO1001。支付金额是99元，支付渠道是支付宝。'))
        changed=await ok(post,next_body(first,'切换订单 #DEMO2001。'))
        assert set(changed['workflow']['pause']['missing'])=={'amount','payment_channel','payment_date'}
        assert changed['workflow']['tool_attempts']==[]
        review=await ok(post,start_body())
        assert (await post(next_body(review,'切换订单 #DEMO2001。'))).status_code==409
        new=await ok(post,start_body('订单号是 #DEMO2001。支付金额是50元，支付渠道是微信；支付日期是2026-11-02。'))
        assert new['workflow']['task_complete']
        assert new['workflow']['order_observation']['record']['order_id']=='DEMO2001'
    asyncio.run(scenario())


def test_duplicates_and_stale_cursor_do_not_repeat_graph_calls(bridge):
    api,service,post,chain=bridge
    async def scenario():
        body=start_body()
        first=await ok(post,body)
        again=await ok(post,body)
        assert again['workflow']==first['workflow']
        assert len(again['workflow']['tool_attempts'])==2
        changed=copy.deepcopy(body);changed['message']='不同输入'
        assert (await post(changed)).status_code==409
        missing=await ok(post,start_body('订单号是 #DEMO1001。'))
        request=next_body(missing,'支付金额是99元。',request_id='once')
        next_result=await ok(post,request)
        assert (await ok(post,request))['workflow']==next_result['workflow']
        request['workflow']['request_id']='stale'
        assert (await post(request)).status_code==409
    asyncio.run(scenario())


@pytest.mark.parametrize('user,conv',[('other','c1'),('demo-user','other')])
def test_chat_task_owner_and_conversation_isolation(bridge,user,conv):
    api,service,post,chain=bridge
    async def scenario():
        first=await ok(post,start_body())
        request=next_body(first,action='status');request.update(user_id=user,conv_id=conv)
        assert (await post(request)).status_code==404
    asyncio.run(scenario())


def test_normal_chat_while_task_waits_uses_original_chain(bridge):
    api,service,post,chain=bridge
    async def scenario():
        first=await ok(post,start_body('订单号是 #DEMO1001。'))
        # No workflow metadata: same user/conversation still follows original Agent path.
        data,ordinary=await chain[0]('退款申请审核要多久？',user='demo-user',conv='c1')
        assert ordinary['workflow'] is None
        assert len(chain[3])==1
        status=await ok(post,next_body(first,action='status'))
        assert status['workflow']['field_view']==first['workflow']['field_view']
    asyncio.run(scenario())


def test_disabled_remote_and_missing_conversation_are_explicit(bridge,monkeypatch):
    api,service,post,chain=bridge
    async def scenario():
        body=start_body()
        assert (await post(body,client=('203.0.113.1',1))).status_code==403
        body['conv_id']=None
        assert (await post(body)).status_code==422
        monkeypatch.setattr(api,'_workflow_service',None)
        assert (await post(start_body())).status_code==503
        assert chain[3]==[]
    asyncio.run(scenario())


def test_capability_protocol_is_explicit_and_local(bridge,monkeypatch):
    import httpx
    api,service,post,chain=bridge
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as c:
            response=await c.get('/workflow-demo/capabilities')
            assert response.json()=={'protocol':'echomind.workflow-chat.v1','enabled':True,'simulation':True,'approval_via_chat':False}
            monkeypatch.setattr(api,'_workflow_service',None)
            assert (await c.get('/workflow-demo/capabilities')).json()['enabled'] is False
        assert chain[3]==[]
    asyncio.run(scenario())


def test_graph_is_off_api_event_loop(bridge,monkeypatch):
    api,service,post,chain=bridge
    original=service.start;seen=[]
    def start(**kwargs):
        seen.append(threading.get_ident())
        return original(**kwargs)
    monkeypatch.setattr(service,'start',start)
    async def scenario():
        loop_thread=threading.get_ident()
        await ok(post,start_body())
        assert seen and seen[0]!=loop_thread
    asyncio.run(scenario())


def test_tool_failure_only_retries_via_explicit_chat_action(bridge,tmp_path,monkeypatch):
    api,service,post,chain=bridge
    class Flaky(MockBusiness):
        def __init__(self): self.calls=0
        def lookup_transactions(self,*args):
            self.calls+=1
            if self.calls==1: raise TimeoutError('fake timeout')
            return super().lookup_transactions(*args)
    business=Flaky();flaky=AfterSalesWorkflow(tmp_path/'flaky',business)
    monkeypatch.setattr(api,'_workflow_service',flaky)
    async def scenario():
        first=await ok(post,start_body())
        assert first['workflow']['pause']['kind']=='retry' and business.calls==1
        assert (await post(next_body(first,'继续重试'))).status_code==409
        result=await ok(post,next_body(first,action='retry'))
        assert business.calls==2
        assert result['workflow']['pause']['kind']=='review'
        assert [t['node'] for t in result['workflow']['tool_attempts']].count('lookup_order')==1
    try: asyncio.run(scenario())
    finally: flaky.close()


def test_workflow_context_disabled_does_not_import_graph(monkeypatch):
    import builtins
    from api.workflow_chat import workflow_chat_context
    monkeypatch.delenv('ECHOMIND_CHAT_WORKFLOW_DIR',raising=False)
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name.startswith(('langgraph','workflows.after_sales')):
            raise AssertionError('disabled workflow imported optional graph')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    async def scenario():
        async with workflow_chat_context() as service: assert service is None
    asyncio.run(scenario())


def test_lifespan_closes_optional_storage_on_business_startup_failure(chat_chain,tmp_path,monkeypatch):
    api=importlib.import_module('api.main')
    monkeypatch.setenv('ECHOMIND_CHAT_WORKFLOW_DIR',str(tmp_path/'owned'))
    @asynccontextmanager
    async def failure(app):
        raise RuntimeError('fake business initialization failure')
        yield
    monkeypatch.setattr(api,'_business_lifespan',failure)
    async def scenario():
        with pytest.raises(RuntimeError):
            async with api.lifespan(api.app): pass
        assert api._workflow_service is None
    asyncio.run(scenario())
    restored=AfterSalesWorkflow(tmp_path/'owned')
    restored.close()


def test_save_actual_chat_states_for_frontend(bridge,tmp_path,monkeypatch):
    import json
    api,service,post,chain=bridge
    async def scenario():
        missing=await ok(post,start_body('订单号是 #DEMO1001。'))
        conflict=await ok(post,start_body('订单号是 #DEMO1001。支付金额是99元，支付金额是100元。'))
        review=await ok(post,start_body())
        completed=await ok(post,start_body('订单号是 #DEMO2001。支付金额是50元，支付渠道是微信，支付日期是2026-11-02。'))
        _,ordinary=await chain[0]('退款申请审核要多久？')
        class Broken(MockBusiness):
            def lookup_transactions(self,*args): raise TimeoutError('offline fixture')
        broken=AfterSalesWorkflow(tmp_path/'broken',Broken())
        monkeypatch.setattr(api,'_workflow_service',broken)
        try: error=await ok(post,start_body())
        finally:
            broken.close()
            monkeypatch.setattr(api,'_workflow_service',service)
        fixtures={'missing':missing,'conflict':conflict,'review':review,'completed':completed,'error':error,'ordinary':ordinary}
        (tmp_path/'workflow-api-fixtures.json').write_text(json.dumps(fixtures,ensure_ascii=False,indent=2),encoding='utf-8')
    asyncio.run(scenario())

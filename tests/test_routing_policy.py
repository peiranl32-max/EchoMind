"""Real native/graph dispatch and /chat observations; all SDK/storage are fake."""
import asyncio
import json

import pytest

from agents.agent_orchestrator import AgentResponse, AgentType, RoutingDecision
from core.intent_recognizer import IntentCategory
from evaluation.routing_policy.journal import CURRENT
from test_graph_orchestrator import make, install, request as routing_request
from test_billing_chat import chat_chain

def load(directory):
    decisions, outcomes = {}, {}
    events = directory / 'events.jsonl'
    if events.exists():
        for line in events.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            target = {'decision': decisions, 'outcome': outcomes}[event['kind']]
            key = event['observation_id']
            assert key not in target
            target[key] = event
    assert not (directory / 'feedback.jsonl').exists()
    return decisions, outcomes


@pytest.fixture
def observed(monkeypatch,tmp_path):
    monkeypatch.setenv('ECHOMIND_ROUTING_LOG_DIR',str(tmp_path/'journal'))
    return tmp_path/'journal'


@pytest.mark.parametrize('backend',['native','langgraph'])
@pytest.mark.parametrize('scenario',['single','multi','multi_routed','fallback','exception','clarify'])
def test_actual_dispatch_observation_and_privacy(monkeypatch,observed,backend,scenario):
    o=make(monkeypatch,backend);calls=[];outcomes={}
    req=routing_request(message='登录401已解决，现在只问退款；订单号 EM_PRIVATE，电话13800000000',
                user_id='PRIVATE_USER',conv_id='PRIVATE_SESSION',context='PRIVATE_CONTEXT',
                history=[{'role':'user','content':'PRIVATE_HISTORY'}])
    if scenario=='fallback':outcomes[AgentType.BILLING]=AgentResponse(AgentType.BILLING,'PRIVATE_FAILURE',False)
    if scenario=='exception':outcomes[AgentType.BILLING]=RuntimeError('PRIVATE_SECRET_ERROR')
    if scenario=='clarify':req.intent=IntentCategory.OTHER;req.intent_confidence=.1
    if scenario=='multi_routed':
        req.message='登录401仍未解决，同时核实重复扣款'
        req.intent=IntentCategory.TECHNICAL_LOGIN
    install(o,outcomes,calls)
    async def compose(req,rows):
        from agents.agent_orchestrator import ComposedText
        return ComposedText('PRIVATE_ANSWER',True)
    o._composer.compose=compose
    async def run():
        if scenario=='multi':return await o.run_parallel(req,RoutingDecision(AgentType.TECHNICAL,[AgentType.BILLING]))
        return await o.run(req)
    if scenario=='exception':
        with pytest.raises(RuntimeError,match='PRIVATE_SECRET_ERROR'):asyncio.run(run())
        result=None
    else:result=asyncio.run(run())
    decisions,results=load(observed)
    assert len(decisions)==len(results)==1
    decision=next(iter(decisions.values()));outcome=results[decision['observation_id']]
    if result is not None:assert result.routing_observation_id==decision['observation_id']
    assert outcome['sdk_attempts'] is None and outcome['token_usage'] is None
    assert outcome['quality_verdict'] is None
    assert decision['allowed_actions']==[decision['selected_aux']]
    assert decision['required_aux']==decision['selected_aux']
    if scenario=='fallback':
        assert decision['primary_agent']=='billing' and outcome['result_agent_type']=='general'
    if scenario=='exception':assert outcome['status']=='exception' and outcome['error_type']=='RuntimeError'
    if scenario=='clarify':assert decision['clarification'] and not calls
    if scenario=='multi':assert decision['decision_kind']=='caller_provided' and decision['propensity'] is None
    if scenario=='multi_routed':
        assert decision['decision_kind']=='rules' and decision['selected_aux']==['billing']
        assert decision['propensity']==1.0
    text=(observed/'events.jsonl').read_text(encoding='utf-8')
    for secret in ['PRIVATE','13800000000','EM_PRIVATE','订单号','登录401','request_id','user_id','conv_id']:
        assert secret not in text
    assert CURRENT.get() is None


def test_disabled_is_default_and_creates_no_journal(monkeypatch,tmp_path):
    monkeypatch.delenv('ECHOMIND_ROUTING_LOG_DIR',raising=False)
    o=make(monkeypatch,'native');install(o,{},[])
    result=asyncio.run(o.run(routing_request()))
    assert o._routing_journal is None and result.routing_observation_id is None


@pytest.mark.parametrize('phase',['selection','outcome'])
def test_journal_failure_does_not_change_response_or_invent_clarification(monkeypatch,observed,phase):
    o=make(monkeypatch,'native');install(o,{},[]);append=o._routing_journal.append
    def failing(event,*args):
        if (phase=='selection' and event['kind']=='decision') or (phase=='outcome' and event['kind']=='outcome'):
            raise OSError('PRIVATE_DISK_ERROR')
        return append(event,*args)
    monkeypatch.setattr(o._routing_journal,'append',failing)
    result=asyncio.run(o.run(routing_request()))
    assert result.response_complete and result.agent_type==AgentType.BILLING
    assert result.routing_observation_id is None and o._routing_journal.errors>=1
    decisions,outcomes=load(observed)
    assert not outcomes
    assert all(not x['clarification'] for x in decisions.values())


def test_unwritable_initialization_does_not_break_routing(monkeypatch,tmp_path):
    path=tmp_path/'file';path.write_text('not a directory')
    monkeypatch.setenv('ECHOMIND_ROUTING_LOG_DIR',str(path))
    o=make(monkeypatch,'native');install(o,{},[])
    assert o._routing_journal is None
    assert asyncio.run(o.run(routing_request())).response_complete


@pytest.mark.parametrize('backend',['native','langgraph'])
def test_concurrent_requests_have_independent_ids_and_single_pairs(monkeypatch,observed,backend):
    o=make(monkeypatch,backend);install(o,{},[])
    async def run():return await asyncio.gather(*(o.run(routing_request(request_id=f'r{i}')) for i in range(8)))
    results=asyncio.run(run());decisions,outcomes=load(observed)
    assert len(decisions)==len(outcomes)==8
    assert {x.routing_observation_id for x in results}==set(decisions)


@pytest.mark.parametrize('backend',['native','langgraph'])
def test_cancellation_recorded_without_context_leak_or_replay(monkeypatch,observed,backend):
    o=make(monkeypatch,backend);install(o,{},[]);calls=[]
    async def scenario():
        started=asyncio.Event()
        async def pending(req):
            calls.append(1);started.set();await asyncio.Event().wait()
        o._pool[AgentType.BILLING][0].handle=pending
        task=asyncio.create_task(o.run(routing_request()))
        await asyncio.wait_for(started.wait(),5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):await task
    asyncio.run(scenario())
    assert calls==[1] and CURRENT.get() is None
    _,outcomes=load(observed)
    row=next(iter(outcomes.values()))
    assert row['status']=='exception' and row['error_type']=='CancelledError'


def test_graph_preserves_library_error_for_self_raised_cancellation(monkeypatch,observed):
    from langgraph.errors import NodeCancelledError
    o=make(monkeypatch,'langgraph');install(o,{},[])
    async def cancel(req):raise asyncio.CancelledError()
    o._pool[AgentType.BILLING][0].handle=cancel
    with pytest.raises(NodeCancelledError):asyncio.run(o.run(routing_request()))
    assert next(iter(load(observed)[1].values()))['error_type']=='NodeCancelledError'


def test_actual_chat_returns_join_id_and_only_allowlisted_logs(observed, request):
    # Resolve chat_chain only after observed sets the journal directory.
    send, *_ = request.getfixturevalue('chat_chain')
    async def run():
        await send('我想退款，需要哪些信息？')
        _,body=await send('订单号是 #EM4001，支付金额99元，支付宝。')
        return body
    body=asyncio.run(run())
    decisions,outcomes=load(observed)
    assert len(decisions)==len(outcomes)==2
    assert body['routing_observation_id'] in outcomes
    text=(observed/'events.jsonl').read_text(encoding='utf-8')
    assert all(x not in text for x in ('EM4001','支付宝','99元','billing_fields','raw_response_text'))

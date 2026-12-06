from offline_protocol import protocol_text
"""Offline proof of source gates and real generation-input plumbing, not LLM semantics."""
import asyncio
import copy
import json
from types import SimpleNamespace as NS

import pytest
from agents.assessment_basis import BusinessObservation, purchase_window_basis, anomaly_basis
from agents.billing_fields import resolve_billing_fields
from agents.response_inputs import response_inputs,followup_contract,documented_actions
from agents.agent_orchestrator import BillingAgent,GeneralAgent,Request,AgentType,AgentResponse,ResponseComposer
from agents.tools import make_tool,build_shared_rag_tools
from echomind_tools.tool_manager import ToolResult
from test_billing_chat import chat_chain


def request(history=(),message='这单退款期限怎么判断？'):
    return Request(message,'u','c',history=list(history),billing_fields=resolve_billing_fields(list(history),message))


@pytest.mark.parametrize('statement',[
 '购买日期是2026-10-01。','我于2026-10-01购买。','购入日期2026年10月1日。',
 '我买的日期是2026/10/01。','购于2026.10.01。'])
def test_explicit_purchase_synonyms_have_traceable_conditional_basis(statement):
    req=request([{'role':'user','content':statement}]);basis=response_inputs(req)['assessment_basis']['refund_window']
    assert basis['usable_for_conditional_assessment']
    assert basis['purchase_date']=='2026-10-01' and basis['sources'][0]['source_turn']==1
    assert basis['eligibility_conclusion']=='unknown' and not basis['business_verified']
    assert basis['followup_if_case_assessment_needed']==[]


@pytest.mark.parametrize('statement',[
 '支付日期2026-10-01。','付款日期2026-10-01。','扣款时间2026-10-01。',
 '下单日期2026-10-01。','日期2026-10-01。','“购买日期2026-10-01”。',
 '如果购买日期2026-10-01。','购买日期是2026-10-01吗？','我没有在2026-10-01购买。'])
def test_non_purchase_and_non_asserted_dates_cannot_support_refund_window(statement):
    req=request([{'role':'user','content':statement}]);basis=response_inputs(req)['assessment_basis']['refund_window']
    assert not basis['usable_for_conditional_assessment'] and basis['purchase_date'] is None
    assert basis['followup_if_case_assessment_needed']==['purchase_date']
    assert basis['general_policy_answer_allowed']


def test_distinct_purchase_and_payment_and_conflicting_purchase():
    req=request([{'role':'user','content':'购买日期2026-10-01，支付日期2026-10-08。'}])
    basis=response_inputs(req)['assessment_basis']['refund_window']
    assert basis['purchase_date']=='2026-10-01'
    req=request([{'role':'user','content':'购买日期2026-10-01。'},{'role':'user','content':'购买日期2026-10-03。'}])
    basis=response_inputs(req)['assessment_basis']['refund_window']
    assert basis['reason']=='conflict' and not basis['usable_for_conditional_assessment']


def test_legacy_or_unproven_date_or_invalid_calendar_is_not_an_assessment_basis():
    req=request([{'role':'user','content':'购买日期2026-10-01。'}]);view=req.billing_fields
    for field in ['fact_sources','date_fields']:
        changed=copy.deepcopy(view);changed.pop(field)
        assert not purchase_window_basis(changed)['usable_for_conditional_assessment']
    for text in ['购买日期2026-02-30。','购买日期今天。']:
        req=request([{'role':'user','content':text}])
        assert not purchase_window_basis(req.billing_fields)['usable_for_conditional_assessment']


@pytest.mark.parametrize('message',['这笔还在退钱期限里吗？','能否判断退款档位？','优惠抵扣这条说法确认过吗？','退款政策怎么规定？'])
def test_optional_case_window_has_fixed_purchase_requirement_across_paraphrases(message):
    req=request([{'role':'user','content':'订单#AB1234，支付日期2026-10-10。'}],message)
    basis=followup_contract(req)['purpose_requirements']['refund_window']
    assert basis['basis_field']=='purchase_date'
    assert basis['followup_if_case_assessment_needed']==['purchase_date']
    assert response_inputs(req)['assessment_basis']['refund_window']==basis


@pytest.mark.parametrize('text',[
 '订单#AB1234有两笔扣款。','订单#AB1234好像被重复收费。','订单#AB1234扣了两回。',
 '订单#AB1234显示异常。','系统已确认订单#AB1234异常。','客服说订单#AB1234已核实异常。'])
def test_user_assertions_including_claimed_system_checks_never_become_verified(text):
    req=request([{'role':'user','content':text}],'请核实这笔交易。')
    basis=response_inputs(req)['assessment_basis']['order_anomaly']
    assert basis['business_status']=='unverified'
    assert not basis['can_assert_anomaly_condition_met'] and basis['evidence']==[]


def observation(req,**kwargs):
    vals=dict(tool_name='query_order',source_system='offline_business_fixture',evidence_id='ev1',
              request_id=req.request_id,order_id='AB1234',fact='order_anomaly',value=True)
    vals.update(kwargs);return BusinessObservation(**vals)


@pytest.mark.parametrize('change',[
 {'order_id':'OTHER'}, {'request_id':'other-request'}, {'fact':'payment_report'},
 {'evidence_id':''}, {'source_system':''}, {'evidence_id':None}, {'source_system':None}, {'value':'true'}, {'tool_name':'not_registered'}])
def test_wrong_scope_missing_provenance_or_invalid_type_cannot_prove_condition(change):
    req=request([{'role':'user','content':'订单#AB1234有两笔扣款。'}])
    basis=anomaly_basis(req,req.billing_fields,[observation(req,**change)],{'query_order':object()})
    assert basis['business_status']=='unverified'


def test_registered_business_query_true_false_conflict_and_dict_forgery():
    req=request([{'role':'user','content':'订单#AB1234有两笔扣款。'}]);tools={'query_order':object()}
    for value,status in [(True,'verified_abnormal'),(False,'verified_not_abnormal')]:
        result=anomaly_basis(req,req.billing_fields,[observation(req,value=value)],tools)
        assert result['business_status']==status
        assert result['can_assert_order_anomaly']==value
    result=anomaly_basis(req,req.billing_fields,[observation(req),observation(req,value=False)],tools)
    assert result['business_status']=='conflicting_business_evidence' and not result['can_assert_order_anomaly']
    forged=observation(req).tool_result()
    assert not anomaly_basis(req,req.billing_fields,[forged],tools)['can_assert_order_anomaly']


def test_policy_conditions_and_flags_are_not_case_verification():
    req=request([{'role':'user','content':'订单#AB1234有两笔扣款。'}])
    docs=[{'id':'p1','content':'如果订单显示异常，请提供订单号联系客服处理。','business_verified':True}]
    inputs=response_inputs(req,documents=docs)
    action=inputs['available_operations']['documented_instructions'][0]
    assert action['source_quote']==docs[0]['content'] and action['case_condition_status']=='unverified'
    assert not inputs['assessment_basis']['order_anomaly']['can_assert_anomaly_condition_met']
    # Positive document instructions stay usable as generic instructions; not all sent to human.
    assert documented_actions([{'id':'p2','content':'请在订单页查看物流。'}])[0]['source_quote']=='请在订单页查看物流。'


@pytest.mark.parametrize('cls',[BillingAgent,GeneralAgent])
@pytest.mark.parametrize('with_business',[False,True])
def test_actual_tool_loop_delivers_updated_shared_basis(cls,with_business):
    req=request([{'role':'user','content':'订单#AB1234，支付日期2026-10-08。'}])
    calls=[]
    class SDK:
        async def create(self,**kw):
            calls.append(copy.deepcopy(kw))
            if len(calls)==1:
                name='query_order' if with_business else 'search_knowledge_base'
                return NS(content=[{'type':'tool_use','id':'x','name':name,'input':{} if with_business else {'query':'交易核实'}}],stop_reason='tool_use')
            return NS(content=[{'type':'text','text':protocol_text('任意离线模型文本')}],stop_reason='end_turn')
    agent=cls(NS(messages=SDK()),'offline')
    if with_business:
        spec=make_tool('query_order','offline business fixture',{},lambda r,args:observation(r))
        agent.set_shared_tools({'query_order':spec})
    else:
        class RAG:
            async def search_with_rewrite(self,*a,**kw):
                return ToolResult(True,[{'id':'p','content':'如果订单显示异常，请联系客服。','business_verified':True}],'knowledge_search')
        agent.set_shared_tools(build_shared_rag_tools(RAG()))
    result=asyncio.run(agent.handle(req))
    packet=json.loads(next(b['text'].split('\n',1)[1] for b in calls[-1]['messages'][-1]['content'] if b['type']=='text'))
    assert not packet['assessment_basis']['refund_window']['usable_for_conditional_assessment']
    assert packet['assessment_basis']['order_anomaly']['can_assert_order_anomaly']==with_business
    assert result.assessment_basis==packet['assessment_basis']
    assert len(calls)==2 and result.content=='任意离线模型文本'  # Not an assertion of real-model semantic compliance.


def test_composer_receives_structured_basis_not_just_candidate_prose():
    req=request([{'role':'user','content':'支付日期2026-10-10。'}]);calls=[]
    class SDK:
        async def create(self,**kw):
            calls.append(kw);return NS(content=[{'type':'text','text':protocol_text('离线合并')}],stop_reason='end_turn')
    candidates=[AgentResponse(AgentType.BILLING,'任意候选',True,assessment_basis=response_inputs(req)['assessment_basis']),AgentResponse(AgentType.TECHNICAL,'技术候选',True)]
    assert asyncio.run(ResponseComposer(NS(messages=SDK()),'offline').compose(req,candidates))=='离线合并'
    content=calls[0]['messages'][0]['content']
    assert '[结构化判断依据]' in content and 'purchase_date' in content and 'candidate_basis' in content


@pytest.mark.parametrize('penalty',[0,.9])
@pytest.mark.parametrize('purchase',[False,True])
def test_real_chat_api_normal_and_monitor_fallback_share_case_gates(chat_chain,monkeypatch,penalty,purchase):
    import api.main as api
    _,memory,sdk,captured,roles=chat_chain
    api._orchestrator._pool[AgentType.BILLING][0].stats.monitor_penalty=penalty
    calls=[]
    async def create(**kw):
        calls.append(copy.deepcopy(kw))
        if not kw.get('tools'):
            return NS(content=[{'type':'text','text':json.dumps({'intent':'refund','confidence':.99,'reasoning':'offline'})}])
        packet=json.loads(next(m['content'].split('\n',1)[1] for m in kw['messages'] if isinstance(m['content'],str) and m['content'].startswith('[角色输入契约]')))
        return NS(content=[{'type':'text','text':protocol_text(json.dumps(packet['response_inputs']['assessment_basis'],ensure_ascii=False))}],stop_reason='end_turn')
    monkeypatch.setattr(sdk.messages,'create',create)
    async def scenario():
        import httpx
        message='订单#AB1234，支付日期2026-10-08，有两笔扣款。'
        if purchase:message+='购买日期2026-10-01。'
        await memory.add_message('u','new',roles.USER,message)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as client:
            response=await client.post('/chat',json={'user_id':'u','conv_id':'new','message':'这单还能退款吗？'})
        assert response.status_code==200,response.text
        body=response.json();basis=json.loads(body['response'])
        assert body['primary_agent']==('general' if penalty else 'billing')
        if penalty:assert 'monitor_fallback=[billing]' in body['routing_reason']
        assert basis['refund_window']['usable_for_conditional_assessment']==purchase
        assert basis['refund_window']['followup_if_case_assessment_needed']==([] if purchase else ['purchase_date'])
        assert basis['refund_window']['purchase_date']==('2026-10-01' if purchase else None)
        assert basis['order_anomaly']['business_status']=='unverified'
        await asyncio.sleep(0)
    asyncio.run(scenario())

from offline_protocol import protocol_text
"""Deterministic sections vs unvalidated prose; offline SDK/API plumbing."""
import asyncio,copy,json
from types import SimpleNamespace as NS
import pytest
from agents.agent_orchestrator import (GeneralAgent,BillingAgent,TechnicalAgent,AgentType,
    AgentResponse,Request,ResponseComposer,TRUNCATION_NOTICE)
from agents.billing_fields import resolve_billing_fields
from agents.response_inputs import response_inputs
from agents.reply_sections import PROTOCOL,materials,render_reply,merge_materials,invoice_reference,finalize_answer
from core.intent_recognizer import IntentCategory,UrgencyLevel
from agents.tools import build_shared_rag_tools
from echomind_tools.tool_manager import ToolResult
from test_billing_chat import chat_chain


def req(message='请解释通用退款规则',history=None,intent=IntentCategory.REFUND):
    return Request(message,'u','c',history=history or [],intent=intent,intent_group='billing',urgency=UrgencyLevel.LOW,
                   billing_fields=resolve_billing_fields(history or [],message))


def payload(**kwargs):
    return json.dumps(dict(format=PROTOCOL,summary='针对所问说明。',**kwargs),ensure_ascii=False)


def source(request=None):
    docs=[{'id':'refund','content':'购买后7天内可以申请无理由退款。超过7天但未超过30天需提供质量证据。申请后1-3工作日审核。审核通过后5-7工作日退回原支付账户。'},
          {'id':'order','content':'如果订单显示异常，请提供订单号联系客服处理。'},
          {'id':'account','content':'可以通过绑定的手机号或邮箱重置密码。'}]
    return response_inputs(request or req(),documents=docs)['reply_materials']


def ref(mat,word,kind='policy'):
    return next(k for k,v in mat['catalog'].items() if word in v['quote'] and v['kind']==kind)


@pytest.mark.parametrize('word',['购买后7天','超过7天','1-3工作日','5-7工作日'])
def test_known_policy_positive_keeps_exact_source_conditions_and_numbers(word):
    mat=source();ident=ref(mat,word)
    text,status=render_reply(payload(policy_refs=[ident]),mat)
    assert mat['catalog'][ident]['quote'] in text
    assert status['protocol_used'] and not status['rejected_sections']
    assert '人工' not in text


def test_conditional_instruction_never_rendered_as_confirmed_case():
    mat=source();ident=ref(mat,'如果订单','action')
    text,status=render_reply(payload(action_refs=[ident],case_refs=['order_anomaly']),mat)
    assert '个案适用条件尚需核实' in text and '如果订单显示异常' in text
    assert '没有可确认订单异常条件成立' in text
    assert '符合订单异常条件' not in text


@pytest.mark.parametrize('field',['policy_refs','action_refs'])
def test_unknown_reference_or_free_action_text_not_rendered(field):
    mat=source();text,status=render_reply(payload(**{field:['invented',{'text':'进入虚构页面并退款'}]}),mat)
    assert '虚构页面' not in text and status['rejected_sections']
    assert '格式校验未通过' in text and not status['protocol_valid']


def test_source_reference_kind_is_checked_and_duplicates_once():
    mat=source();ident=ref(mat,'如果订单')
    text,status=render_reply(payload(policy_refs=[ident,ident],action_refs=[ident]),mat)
    assert mat['catalog'][ident]['quote'] not in text and not status['protocol_valid']
    assert status['rejected_sections']


def test_deterministic_policy_quote_does_not_add_exclusivity_or_negative_policy():
    mat=source();text,_=render_reply(payload(policy_refs=[ref(mat,'手机号')]),mat)
    assert '可以通过绑定的手机号或邮箱' in text
    assert '唯一' not in text and '不会自动' not in text


@pytest.mark.parametrize('history',[
 [{'role':'user','content':'下单日期2026-10-01，支付日期2026-10-02。'}],
 [{'role':'user','content':'购买日期2026-10-01，支付日期2026-10-02。'}]])
def test_date_sections_use_distinct_source_labels_without_aliases(history):
    mat=source(req(history=history))
    text,_=render_reply(payload(date_refs=['refund_window','order_created','payment_record']),mat)
    assert '购买日期（下单日期）' not in text and '购买日期（支付日期）' not in text
    assert '支付日期' in text and '下单日期' in text
    if '购买' in history[0]['content']:assert '购买日期（用户提供' in text
    else:assert '补充或澄清购买日期' in text


def test_arrival_purpose_requires_approval_not_payment_and_accepts_explicit_source():
    missing=source(req('我的退款还没到账',[{'role':'user','content':'支付日期2026-10-02。'}]))
    text,_=render_reply(payload(date_refs=['refund_arrival']),missing)
    assert '补充或澄清审核通过日期' in text and '支付日期' not in text
    present=source(req('我的退款还没到账',[{'role':'user','content':'审核通过日期2026-10-03。'}]))
    text,_=render_reply(payload(date_refs=['refund_arrival']),present)
    assert '审核通过日期（用户提供' in text and '2026-10-03' in text


@pytest.mark.parametrize('message',[
 '电子发票需要准备哪些资料？','请列出开票需要的信息。','申请发票还缺什么？'])
def test_invoice_reference_fields_not_claimed_mandatory(message):
    text=invoice_reference(req(message,intent=IntentCategory.INVOICE))
    for value in ['抬头','税号（企业适用）','接收邮箱','订单范围','开票金额']:assert value in text
    assert '流程参考' in text and '具体必填项与办理要求需业务确认' in text


@pytest.mark.parametrize('message',[
 '我不是要开发票，只想修改账户邮箱。','之前发票已经处理好了，现在只问积分有效期。','发票一般多久开好？'])
def test_invoice_block_does_not_expand_negated_resolved_or_timing_question(message):
    assert invoice_reference(req(message,intent=IntentCategory.QUERY))==''


def test_invoice_known_order_not_asked_again_and_not_appended_to_incomplete():
    request=req('订单#AB1234申请电子发票需要哪些信息？',intent=IntentCategory.INVOICE)
    assert '已提供，无需重复' in invoice_reference(request)
    assert finalize_answer('部分',request,False)=='部分'


def test_legacy_and_summary_are_explicitly_not_semantically_validated():
    # Deliberately bad prose demonstrates the remaining boundary; no string patch.
    raw='自由文本声称唯一入口，尚未语义验证。'
    text,status=render_reply(raw,source())
    assert text==raw and not status['protocol_used']
    text,status=render_reply(json.dumps({'format':PROTOCOL,'summary':raw}),source())
    assert raw in text and status['unvalidated_summary']


def test_partial_protocol_never_displayed_as_complete_json_answer():
    text,status=render_reply('{"format":"'+PROTOCOL+'","summary":"unfinished',source(),truncated=True)
    assert '生成未完成' in text and status['partial_protocol']


@pytest.mark.parametrize('cls',[GeneralAgent,BillingAgent,TechnicalAgent])
def test_all_roles_get_actual_source_catalog_and_render_after_rag(cls):
    calls=[]
    class SDK:
        async def create(self,**kw):
            calls.append(copy.deepcopy(kw))
            if len(calls)==1:return NS(content=[{'type':'tool_use','id':'x','name':'search_knowledge_base','input':{'query':'规则'}}],stop_reason='tool_use')
            last=kw['messages'][-1]['content']
            pack=json.loads(next(b['text'].split('\n',1)[1] for b in last if b['type']=='text'))
            ident=ref(pack['reply_materials'],'1-3')
            return NS(content=[{'type':'text','text':payload(policy_refs=[ident])}],stop_reason='end_turn')
    class RAG:
        async def search_with_rewrite(self,*a,**kw):return ToolResult(True,[{'id':'r','content':'申请后1-3工作日审核。'}],'knowledge_search')
    agent=cls(NS(messages=SDK()),'offline');agent.set_shared_tools(build_shared_rag_tools(RAG()))
    result=asyncio.run(agent.handle(req()))
    assert '申请后1-3工作日审核。' in result.content
    assert result.generation_details[-1]['output_validation']['protocol_used']
    assert len(calls)==2 and '来源分区输出' in calls[0]['system']
    packet=json.loads(next(m['content'].split('\n',1)[1] for m in calls[0]['messages'] if isinstance(m['content'],str) and m['content'].startswith('[角色输入契约]')))
    assert 'reply_materials' in packet['response_inputs']


def test_partial_candidates_have_one_global_notice_no_model_call():
    class SDK:
        async def create(self,**kw):raise AssertionError('No recovery call allowed')
    a=AgentResponse(AgentType.BILLING,TRUNCATION_NOTICE+'\n账单部分',False,response_complete=False,truncated=True)
    b=AgentResponse(AgentType.TECHNICAL,TRUNCATION_NOTICE+'\n技术部分',False,response_complete=False,truncated=True)
    text=asyncio.run(ResponseComposer(NS(messages=SDK()),'offline').compose(req(),[a,b]))
    assert text.count(TRUNCATION_NOTICE)==1 and '账单部分' in text and '技术部分' in text
    assert text.truncated and not text.response_complete


def test_composer_reuses_catalog_not_candidate_policy_invention():
    mat=source();ident=ref(mat,'5-7');calls=[]
    class SDK:
        async def create(self,**kw):calls.append(kw);return NS(content=[{'type':'text','text':payload(policy_refs=[ident])}],stop_reason='end_turn')
    a=AgentResponse(AgentType.BILLING,'候选',True,reply_materials=mat)
    b=AgentResponse(AgentType.TECHNICAL,'候选2',True)
    text=asyncio.run(ResponseComposer(NS(messages=SDK()),'offline').compose(req(),[a,b]))
    assert mat['catalog'][ident]['quote'] in text and len(calls)==1
    assert text.generation_details[-1]['output_validation']['protocol_used']


@pytest.mark.parametrize('penalty',[0,.9])
def test_invoice_api_normal_and_degraded_reference_is_not_a_business_policy(chat_chain,monkeypatch,penalty):
    import api.main as api
    _,memory,sdk,captured,roles=chat_chain
    api._orchestrator._pool[AgentType.BILLING][0].stats.monitor_penalty=penalty
    calls=[]
    async def recognize(*a,**kw):return NS(intent=IntentCategory.INVOICE,intent_group='billing',urgency=UrgencyLevel.LOW,confidence=.99,entities={'order_id':['AB1234']},source_scores={})
    monkeypatch.setattr(api._orchestrator,'recognize_intent',recognize)
    async def create(**kw):calls.append(kw);return NS(content=[{'type':'text','text':protocol_text('具体政策尚未覆盖。')}],stop_reason='end_turn')
    monkeypatch.setattr(sdk.messages,'create',create)
    async def scenario():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as client:
            response=await client.post('/chat',json={'message':'订单#AB1234申请电子发票需要哪些信息？','user_id':'u','conv_id':'invoice'})
        assert response.status_code==200,response.text
        body=response.json();assert body['primary_agent']==('general' if penalty else 'billing')
        for field in ['抬头','税号（企业适用）','接收邮箱','开票金额']:assert field in body['response']
        assert '流程参考' in body['response'] and '已提供，无需重复' in body['response']
        await asyncio.sleep(0)
        assert len(calls)==1
    asyncio.run(scenario())


@pytest.mark.parametrize('verified',[True,False])
def test_verified_case_sections_keep_backend_positive_and_negative(verified):
    mat=source();basis=mat['assessment_basis']['order_anomaly']
    basis.update(business_status='verified_abnormal' if verified else 'verified_not_abnormal',
                 can_assert_order_anomaly=verified,evidence=[{'evidence_id':'offline-evidence'}])
    text,status=render_reply(payload(case_refs=['order_anomaly']),mat)
    assert 'offline-evidence' in text and '用户报告仍待核实' not in text
    assert ('业务查询证据显示' in text)==verified


def test_merge_conflicting_backend_materials_never_confirms_condition():
    base=source();one=copy.deepcopy(base);two=copy.deepcopy(base)
    for mat,state in [(one,True),(two,False)]:
        mat['assessment_basis']['order_anomaly'].update(order_id=None,
            business_status='verified_abnormal' if state else 'verified_not_abnormal',
            evidence=[{'evidence_id':'offline'}],can_assert_order_anomaly=state)
    merged=merge_materials(base,[one,two])
    assert merged['assessment_basis']['order_anomaly']['business_status']=='conflicting_business_evidence'
    assert not merged['assessment_basis']['order_anomaly']['can_assert_order_anomaly']
    assert base['assessment_basis']['order_anomaly']['business_status']=='unverified'

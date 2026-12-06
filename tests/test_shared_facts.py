from offline_protocol import protocol_text
"""Typed facts and shared response input contracts. No real model or database."""
import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from agents.billing_fields import resolve_billing_fields,billing_fields_for_request
from agents.response_inputs import response_inputs,documented_actions
from agents.agent_orchestrator import GeneralAgent,BillingAgent,Request,AgentType
from agents.tools import check_billing_fields,build_shared_rag_tools
from echomind_tools.tool_manager import ToolResult
from test_billing_chat import chat_chain


@pytest.mark.parametrize('text',[
 '你前面说余额不退现金，这项规则确认了吗？',
 '客服说支付渠道应为余额，这是真的吗？',
 '“我通过余额支付99元”这句话可信吗？',
 '假如我用余额支付99元，退款怎么办？',
 '如果支付了99元，渠道是余额，怎么退？',
 '我是否用余额支付了99元？',
 '我用余额支付99元了吗？',
 '我没有用余额支付99元。',
 '你说金额不是99元，而是100元。',
 '余额支付通常不退现金。',
 '政策规定退款到支付宝。',
])
def test_policy_quotes_hypotheses_questions_and_negation_do_not_add_facts(text):
    history=[{'role':'user','content':'订单#AB1234，实付38元，支付宝。'}]
    view=resolve_billing_fields(history,text)
    assert view['fields']['amount']['values']==[{'value':'38 CNY','source_turns':[1]}]
    assert view['fields']['payment_channel']['values']==[{'value':'支付宝','source_turns':[1]}]
    assert view['conflict_fields']==[]
    assert view['excluded_clauses']


@pytest.mark.parametrize('text',[
 '我实际使用余额支付了99元。',
 '支付金额是“99元”，支付渠道是“余额”。',
 '“余额退款规则”是别人说的，但我实际用余额支付了99元。',
])
def test_actual_transactions_including_quoted_scalar_values_are_accepted(text):
    view=resolve_billing_fields([],text)
    assert view['fields']['amount']['values'][0]['value']=='99 CNY'
    assert view['fields']['payment_channel']['values'][0]['value']=='余额'
    assert view['fact_sources']['payment_channel'][0]['raw']=='余额'
    assert view['fact_sources']['amount'][0]['text']


def test_explicit_correction_still_works_without_policy_quote_promoting_a_correction():
    h=[{'role':'user','content':'订单#AB1234，实付38元，支付宝。'}]
    v=resolve_billing_fields(h,'支付渠道更正为余额。')
    assert v['fields']['payment_channel']['values']==[{'value':'余额','source_turns':[2]}]
    assert not v['conflict_fields']


@pytest.mark.parametrize('text', ['“换个订单”。','如果换个订单呢？','我不想换个订单。'])
def test_quoted_hypothetical_or_negated_switch_does_not_clear_order(text):
    v=resolve_billing_fields([{'role':'user','content':'订单#AB1234，38元，支付宝。'}],text)
    assert v['fields']['order_id']['values'][0]['value']=='AB1234'
    assert v['fields']['amount']['status']=='provided'


@pytest.mark.parametrize('text,kind',[
 ('购买日期是2026-10-10。','purchase_date'),
 ('支付日期是2026-10-11。','payment_date'),
 ('日期是2026-10-12。','unknown_date'),
 ('下单日期是2026-10-12。','unknown_date'),
])
def test_date_type_raw_and_source_are_preserved_without_substitution(text,kind):
    v=resolve_billing_fields([],text)
    assert v['date_fields'][kind]['status']=='provided'
    assert all(d['status']=='missing' for k,d in v['date_fields'].items() if k!=kind)
    evidence=v['fact_sources']['date'][0]
    assert evidence['raw'] in text and evidence['text'] in text
    assert evidence['source_turn']==1
    assert evidence['date_kind']==kind.removesuffix('_date')
    assert v['fields']['date']['status']=='provided' # v1 presence compatibility only


def test_purchase_and_payment_dates_differ_without_conflict_or_substitution():
    v=resolve_billing_fields([], '购买日期2026-10-10，支付日期2026-10-12。')
    assert v['date_fields']['purchase_date']['values'][0]['value']=='2026-10-10'
    assert v['date_fields']['payment_date']['values'][0]['value']=='2026-10-12'
    assert not v['conflict_fields'] and not v['date_conflict_fields']
    assert v['legacy_date_kind']=='payment'


def test_same_day_requires_explicit_confirmation_and_correction_is_type_local():
    v=resolve_billing_fields([], '购买日期与支付日期相同，都是2026-10-10。')
    assert v['date_fields']['purchase_date']['values']==v['date_fields']['payment_date']['values']
    h=[{'role':'user','content':'购买日期2026-10-10，支付日期2026-10-12。'}]
    v=resolve_billing_fields(h,'支付日期更正为2026-10-13。')
    assert v['date_fields']['purchase_date']['values'][0]['value']=='2026-10-10'
    assert v['date_fields']['payment_date']['values']==[{'value':'2026-10-13','source_turns':[2]}]


def test_same_kind_date_conflict_and_payment_only_cannot_satisfy_purchase_task():
    h=[{'role':'user','content':'支付日期2026-10-12。'}]
    v=resolve_billing_fields(h,'支付日期2026-10-13。')
    assert v['date_fields']['payment_date']['status']=='conflict'
    req=Request('请判断退款资格。','u','c',billing_fields=resolve_billing_fields(h,'请判断退款资格。'))
    packet=response_inputs(req)
    assert 'purchase_date' in packet['missing_or_conflicting']['missing']
    assert packet['date_fields']['purchase_date']['status']=='missing'
    assert packet['date_fields']['payment_date']['status']=='provided'


@pytest.mark.parametrize('text,status',[
 ('订单#AB1234有两笔交易，交易号TX-A和TX-B。','unknown'),
 ('两笔交易同一天发生。','provided'),
 ('两笔交易同周期吗？','unknown'),
 ('客服说两笔交易同期发生。','unknown'),
 ('两笔交易发生在不同日期。','provided'),
])
def test_temporal_relationships_need_explicit_positive_user_evidence(text,status):
    v=resolve_billing_fields([],text)
    assert v['temporal_relationships']['status']==status
    if status=='provided':
        assert v['temporal_relationships']['values'][0]['source_turn']==1


@pytest.mark.parametrize('cls',[GeneralAgent,BillingAgent])
def test_actual_tool_loop_updates_only_source_documented_operations(cls):
    docs=[{'id':'test-doc','title':'操作说明','content':'请在售后页面点击“申请查件”。审核需要1-3个工作日。'}]
    calls=[]
    class SDK:
        async def create(self,**kwargs):
            calls.append(copy.deepcopy(kwargs))
            if len(calls)==1:return SimpleNamespace(content=[{'type':'tool_use','id':'x','name':'search_knowledge_base','input':{'query':'固定查询'}}])
            return SimpleNamespace(content=[{'type':'text','text':protocol_text('任意离线假输出')}])
    class RAG:
        async def search_with_rewrite(self,*a,**k):return ToolResult(True,docs,'knowledge_search')
    agent=cls(SimpleNamespace(messages=SDK()),'offline');agent.set_shared_tools(build_shared_rag_tools(RAG()))
    req=Request('如何申请查件？','u','c')
    out=asyncio.run(agent._call_llm(req))
    first_packet=json.loads(next(m['content'].split('\n',1)[1] for m in calls[0]['messages'] if isinstance(m['content'],str) and m['content'].startswith('[角色输入契约]')))
    assert first_packet['response_inputs']['available_operations']['documented_instructions']==[]
    blocks=calls[1]['messages'][-1]['content']
    original=json.loads(blocks[0]['content']);assert original['results']==docs
    packet=json.loads(next(b['text'].split('\n',1)[1] for b in blocks if b['type']=='text'))
    actions=packet['available_operations']['documented_instructions']
    assert actions[0]['source_quote']=='请在售后页面点击“申请查件”。'
    assert actions[0]['source_quote'] in docs[0]['content']
    assert packet['policy_evidence'][0]['content']==docs[0]['content']
    assert out.content=='任意离线假输出' # not claiming natural-language compliance


def test_no_entry_evidence_has_no_synthesized_page_path_and_keeps_policy_numbers():
    req=Request('退款政策及配送说明','u','c')
    docs=[{'title':'政策','content':'审核1-3个工作日，到账5-7个工作日。标准配送3-5个工作日。'}]
    packet=response_inputs(req,documents=docs)
    assert packet['available_operations']['documented_instructions']==[]
    assert packet['policy_evidence'][0]['content']==docs[0]['content']
    assert documented_actions([{'content':'入口：订单页点击按钮。'}])==[] # no identifiable source


def test_legacy_view_is_read_without_mutation_or_guessing_event_types():
    empty={'status':'missing','values':[],'business_verified':False}
    view={'scope_status':'selected','fields':{k:copy.deepcopy(empty) for k in ['order_id','amount','date','payment_channel']},
      'missing_fields':['order_id','amount','payment_channel'],'conflict_fields':[],'requires_clarification':False}
    view['fields']['date']={'status':'provided','values':[{'value':'2026-10-10','source_turns':[1]}],'business_verified':False}
    before=copy.deepcopy(view);req=Request('退款资格','u','c',billing_fields=view)
    packet=response_inputs(req)
    assert packet['date_fields']['unknown_date']['status']=='provided'
    assert packet['date_fields']['purchase_date']['status']=='missing'
    assert check_billing_fields(req,{})['fields']['date'] is True
    assert view==before


def test_real_chat_billing_and_monitor_fallback_general_receive_same_state(chat_chain):
    _,memory,sdk,captured,roles=chat_chain
    import api.main as api
    async def scenario():
        import httpx
        packets=[]
        for conv,penalty in [('normal',0),('degraded',.9)]:
            await memory.add_message('u1',conv,roles.USER,'订单#AB1234，支付38元，支付宝，支付日期2026-10-12。')
            api._orchestrator._pool[AgentType.BILLING][0].stats.monitor_penalty=penalty
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://offline') as client:
                response=await client.post('/chat',json={'user_id':'u1','conv_id':conv,'message':'请总结退款还缺哪些信息。'})
            assert response.status_code==200,response.text
            body=response.json()
            assert body['primary_agent']==('general' if penalty else 'billing')
            if penalty:assert 'monitor_fallback' in body['routing_reason']
            assert body['entities']['order_id']==[]
            packet=sdk.messages.packets[-1]
            assert packet['verification_fields']==captured[-1].billing_fields
            assert packet['response_inputs']['date_fields']['purchase_date']['status']=='missing'
            assert packet['response_inputs']['date_fields']['payment_date']['status']=='provided'
            packets.append(packet)
            await asyncio.sleep(0)
        for key in ['verification_fields','followup_contract']:
            assert packets[0][key]==packets[1][key]
        for key in ['known_facts','missing_or_conflicting','date_fields','temporal_relationships']:
            assert packets[0]['response_inputs'][key]==packets[1]['response_inputs'][key]
    asyncio.run(scenario())


def test_typed_known_facts_do_not_mix_raw_date_sources():
    req=Request('请总结。','u','c',billing_fields=resolve_billing_fields([],'购买日期2026-10-10，支付日期2026-10-12。'))
    packet=response_inputs(req)
    for fact in packet['known_facts']:
        if fact['field'].endswith('_date'):
            assert all(source['date_kind']==fact['field'].removesuffix('_date') for source in fact['sources'])


def test_general_policy_question_keeps_state_but_does_not_create_transaction_requests():
    req=Request('退款审核多久，优惠券返还规则是什么？','u','c')
    packet=response_inputs(req)
    assert packet['field_availability']['order_id']['status']=='missing'
    assert packet['missing_or_conflicting']['missing']==[]
    assert packet['missing_or_conflicting']['transaction_collection_needed'] is False


def test_quoted_event_label_does_not_assign_type_to_bare_user_date():
    view=resolve_billing_fields([], '“支付日期”这三个字我看到了，日期是2026-10-12。')
    assert view['date_fields']['unknown_date']['status']=='provided'
    assert view['date_fields']['payment_date']['status']=='missing'


def test_purchase_payment_not_same_day_does_not_duplicate_typed_dates():
    view=resolve_billing_fields([], '购买日期和支付日期不在同一天，购买日期2026-10-10，支付日期2026-10-12。')
    assert view['date_fields']['purchase_date']['values'][0]['value']=='2026-10-10'
    assert view['date_fields']['payment_date']['values'][0]['value']=='2026-10-12'
    assert not view['date_conflict_fields']


@pytest.mark.parametrize('content',[
    '不可以在售后页面点击申请。',
    '入口：尚未提供。',
    '是否可以点击订单页申请？',
])
def test_negative_unknown_or_questioned_document_paths_are_not_available_operations(content):
    assert documented_actions([{'id':'test-source','content':content}])==[]


@pytest.mark.parametrize('message',[
    '支付渠道不是支付宝而是微信。',
    '支付渠道不是“支付宝”而是“微信”。',
    '支付渠道更正为“微信”。',
])
def test_explicit_contrast_or_quoted_scalar_correction_replaces_known_value(message):
    view=resolve_billing_fields([{'role':'user','content':'支付渠道是支付宝。'}],message)
    assert view['fields']['payment_channel']['values']==[{'value':'微信','source_turns':[2]}]
    assert view['conflict_fields']==[]


def test_negative_date_correction_preserves_explicit_event_kind():
    view=resolve_billing_fields([{'role':'user','content':'支付日期2026-10-12。'}],'支付日期不是2026-10-12而是2026-10-13。')
    assert view['date_fields']['payment_date']['values']==[{'value':'2026-10-13','source_turns':[2]}]
    assert view['date_fields']['purchase_date']['status']=='missing'

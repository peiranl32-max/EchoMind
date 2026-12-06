from offline_protocol import protocol_text
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.agent_orchestrator import BillingAgent, Request
from agents.billing_fields import resolve_billing_fields
from agents.tools import check_billing_fields
from core.skill_loader import SkillManager


def make_request(history, current):
    return Request(message=current,user_id='offline',conv_id='offline',
                   billing_fields=resolve_billing_fields(history,current))


@pytest.mark.parametrize('history,current,missing,conflicts,provided,scope',[
    ([{'role':'user','content':'订单#AB1234，支付38元，微信支付。'}], '请继续。',
     ['date'],[],['order_id','amount','payment_channel'],False),
    ([], '订单#AB1234，支付38元，微信支付，2026-10-28。',
     [],[],['order_id','amount','date','payment_channel'],False),
    ([{'role':'user','content':'订单#AB1234，支付38元，微信支付。'}], '支付39元。',
     ['date'],['amount'],['order_id','payment_channel'],False),
    ([], '订单#AB1234和#CD5678。',
     ['amount','date','payment_channel'],['order_id'],[],True),
])
def test_contract_is_derived_from_field_status_without_mutation(history,current,missing,conflicts,provided,scope):
    req=make_request(history,current)
    before=copy.deepcopy(req.billing_fields)
    agent=BillingAgent(SimpleNamespace(),'offline')
    contract=agent._followup_contract(req)
    assert contract['request_missing_fields']==missing
    assert contract['clarify_conflict_fields']==conflicts
    assert contract['do_not_request_provided_fields']==provided
    assert contract['clarify_order_scope']==scope
    assert contract['business_verified'] is False
    assert contract['can_confirm_refund'] is False
    packet=json.loads(agent._build_role_packet(req))
    assert packet['followup_contract']==contract
    assert packet['verification_fields']==before
    assert check_billing_fields(req,{})['billing_fields']==before
    assert req.billing_fields==before


@pytest.mark.parametrize('skill_budget',[5000,100])
def test_authoritative_followup_contract_survives_real_skill_injection_and_truncation(skill_budget):
    manager=SkillManager(str(Path(__file__).resolve().parents[1]/'skills'),max_prompt_chars=skill_budget)
    assert manager.load()
    req=make_request([{'role':'user','content':'订单#AB1234，支付38元，微信支付。'}],'退款还缺什么？')
    agent=BillingAgent(SimpleNamespace(),'offline',skill_manager=manager)
    prompt=agent._build_system_prompt(req)
    assert '[动态 Skills]' in prompt
    tail=prompt.split('[账单补充信息约束]\n',1)[1]
    contract=json.loads(tail.splitlines()[0])
    assert contract==agent._followup_contract(req)
    assert contract['request_missing_fields']==['date']
    assert '正文、可选补充、下一步和结尾' in tail
    assert '未业务核验不等于缺失' in tail
    assert '安全提醒只说明不要发送敏感信息' in tail
    assert '涉及资金处理必须提示需要订单号' not in prompt
    assert '请提供订单号、支付时间和支付渠道' not in prompt


def test_actual_tool_loop_carries_same_contract_before_and_after_tool_result():
    captured=[]
    class Messages:
        async def create(self,**kwargs):
            captured.append(copy.deepcopy(kwargs))
            if len(captured)==1:
                return SimpleNamespace(content=[{'type':'tool_use','id':'offline',
                    'name':'check_billing_fields','input':{}}])
            return SimpleNamespace(content=[{'type':'text','text':protocol_text('任意假模型输出，不代表真实模型遵守约束。')}])
    manager=SkillManager(str(Path(__file__).resolve().parents[1]/'skills'))
    manager.load()
    req=make_request([{'role':'user','content':'订单#AB1234，支付38元，微信支付。'}],'退款还缺什么？')
    before=copy.deepcopy(check_billing_fields(req,{}))
    agent=BillingAgent(SimpleNamespace(messages=Messages()),'offline',skill_manager=manager)
    result=asyncio.run(agent._call_llm(req))
    assert result.content=='任意假模型输出，不代表真实模型遵守约束。'
    assert len(captured)==2
    assert captured[0]['system']==captured[1]['system']
    returned=json.loads(captured[1]['messages'][-1]['content'][0]['content'])
    assert returned==before
    assert returned['missing_fields']==['date']
    assert result.tools_used==['check_billing_fields']

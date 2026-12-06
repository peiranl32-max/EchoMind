from offline_protocol import protocol_text
"""Real /chat ASGI tests, actual memory/recognizer/router/BillingAgent/tool path.

Only provider SDK, Redis data operations, episodic/profile storage are fake.
No lifespan, dotenv, database constructors or real networking runs.
"""
import asyncio
import copy
import importlib
import json
import socket
from collections import defaultdict
from types import SimpleNamespace

import pytest

from agents.billing_fields import resolve_billing_fields


class FakeRedis:
    def __init__(self):
        self.lists = defaultdict(list)
    async def lpush(self, key, value):
        self.lists[key].insert(0, value)
    async def expire(self, *args):
        return True
    async def llen(self, key):
        return len(self.lists[key])
    async def lrange(self, key, start, stop):
        return self.lists[key][start:stop+1]
    async def get(self, key):
        return None


class FakeMessages:
    def __init__(self):
        self.results, self.packets = [], []
    async def create(self, **kwargs):
        if not kwargs.get('tools'):
            if kwargs['messages'][0]['content'].startswith('你是客服 Response Composer'):
                primary = next(x for x in reversed(self.results) if 'billing_fields' in x)
                return SimpleNamespace(content=[{'type':'text','text':protocol_text(json.dumps(primary,ensure_ascii=False))}])
            text = json.dumps({'intent':'refund', 'confidence':.99, 'reasoning':'offline fixture'})
            return SimpleNamespace(content=[{'type':'text','text':text}])
        last = kwargs['messages'][-1]['content']
        if isinstance(last, list):
            data = json.loads(next(b['content'] for b in last if b['type']=='tool_result'))
            self.results.append(data)
            # Fake model echoes actual tool output; assertions do not pretend to
            # assess production natural-language generation quality.
            return SimpleNamespace(content=[{'type':'text','text':protocol_text(json.dumps(data,ensure_ascii=False))}])
        packet = next(m['content'] for m in kwargs['messages'] if isinstance(m['content'],str) and m['content'].startswith('[角色输入契约]'))
        self.packets.append(json.loads(packet.split('\n',1)[1]))
        available = {tool['name'] for tool in kwargs['tools']}
        name = 'check_billing_fields' if 'check_billing_fields' in available else 'inspect_request_context'
        args = {'payment_channel':'模型虚构的渠道'} if name == 'check_billing_fields' else {}
        return SimpleNamespace(content=[{'type':'tool_use','id':'offline-call',
            'name':name,'input':args}])


@pytest.fixture
def chat_chain(monkeypatch):
    import dotenv
    monkeypatch.setattr(dotenv, 'load_dotenv', lambda *a, **k: False)
    api = importlib.import_module('api.main')
    import agents.agent_orchestrator as ao
    import core.intent_recognizer as ir
    from memory.conversation_memory import MemoryManager, MsgRole

    original_connect = socket.socket.connect
    def no_network(sock, address):
        # Windows asyncio needs its loopback wakeup socket pair.
        if isinstance(address, tuple) and address[0] in ('127.0.0.1', '::1'):
            return original_connect(sock, address)
        raise AssertionError('Network is forbidden in offline /chat tests')
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    import httpx
    def blocked(*args, **kwargs):
        raise AssertionError('HTTP is forbidden in offline /chat tests')
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', blocked)
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', blocked)
    sdk = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(ao, 'AsyncAnthropic', lambda **kw: sdk)
    monkeypatch.setattr(ir, 'AsyncAnthropic', lambda **kw: sdk)
    orchestrator = ao.AgentOrchestrator('offline-placeholder')
    orchestrator._intent_recognizer._embedding_enabled = False
    memory = MemoryManager.__new__(MemoryManager)
    memory._redis = FakeRedis()
    async def episodic(*args):
        return ['知识库政策：订单号 #POLICY99，金额777元，微信支付']
    async def profile(*args):
        return {'order_id':'PROFILE99', 'amount':'666元','payment_channel':'微信'}
    async def update(*args):
        return None
    memory._search_episodic, memory._get_profile, memory.update_profile = episodic, profile, update
    monkeypatch.setattr(api, '_memory', memory)
    monkeypatch.setattr(api, '_orchestrator', orchestrator)
    captured = []
    original_run = orchestrator.run
    async def run(req):
        captured.append(copy.deepcopy(req))
        return await original_run(req)
    monkeypatch.setattr(orchestrator, 'run', run)

    async def send(text, user='u1', conv='c1'):
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://offline') as client:
            response = await client.post('/chat', json={'message':text,'user_id':user,'conv_id':conv})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result['primary_agent'] == 'billing'
            data = json.loads(result['response'])
            assert next(p['verification_fields'] for p in reversed(sdk.messages.packets) if 'verification_fields' in p) == data['billing_fields']
            assert not data['business_verified'] and not data['can_confirm_refund']
            await asyncio.sleep(0)  # complete the fake background profile task
            return data, result
    return send, memory, sdk, captured, MsgRole


def test_real_chat_m01_four_turns_and_current_entities_stay_separate(chat_chain):
    send, memory, sdk, captured, roles = chat_chain
    async def scenario():
        first, _ = await send('我想申请退款，需要提供什么信息？')
        assert set(first['missing_fields']) == {'order_id','amount','date','payment_channel'}
        second, _ = await send('订单号是 #EM4001。')
        assert second['fields']['order_id']
        third, api_response = await send('支付金额是 99 元，支付渠道是支付宝；请总结这笔订单退款还需要核验什么。')
        assert third['missing_fields'] == ['date']
        assert third['conflict_fields'] == []
        assert captured[-1].entities['order_id'] == []
        assert api_response['entities']['order_id'] == []
        assert captured[-1].entities['amount'] == ['99 元']
        fields = third['billing_fields']['fields']
        assert fields['order_id']['values'] == [{'value':'EM4001','source_turns':[2]}]
        assert fields['amount']['values'] == [{'value':'99 CNY','source_turns':[3]}]
        assert fields['payment_channel']['values'] == [{'value':'支付宝','source_turns':[3]}]
        fourth, _ = await send('请继续总结还缺什么。')
        assert fourth['missing_fields'] == ['date']
        assert fourth['billing_fields']['fields'] == fields
        assert not fourth['requires_clarification']
    asyncio.run(scenario())


def test_real_chat_ignores_assistant_profiles_episodic_and_model_args(chat_chain):
    send, memory, sdk, captured, roles = chat_chain
    async def scenario():
        await memory.add_message('u1','c1',roles.ASSISTANT,'订单 #FAKE9999，金额888元，支付宝，2026-10-28。')
        data, _ = await send('我想申请退款，需要什么？')
        assert set(data['missing_fields']) == {'order_id','amount','date','payment_channel'}
        assert 'FAKE9999' in captured[-1].context
        assert 'PROFILE99' in captured[-1].context
        assert 'POLICY99' in captured[-1].context
        assert not data['fields']['payment_channel']
    asyncio.run(scenario())


def test_real_chat_attribute_conflict_then_explicit_correction(chat_chain):
    send, *_ = chat_chain
    async def scenario():
        await send('订单 #EM4001，支付99元，支付宝，2026-10-28。')
        conflict, _ = await send('支付金额是100元。')
        assert conflict['conflict_fields'] == ['amount']
        assert conflict['requires_clarification']
        fixed, _ = await send('支付金额更正为100元。')
        assert fixed['conflict_fields'] == []
        assert fixed['missing_fields'] == []
        assert fixed['billing_fields']['fields']['amount']['values'] == [{'value':'100 CNY','source_turns':[3]}]
        assert fixed['billing_fields']['superseded']
    asyncio.run(scenario())


def test_real_chat_multiple_orders_then_selection_does_not_reuse_amount(chat_chain):
    send, *_ = chat_chain
    async def scenario():
        ambiguous, _ = await send('订单 #EM4001 和 #EM5001，金额99元，支付宝。')
        assert ambiguous['conflict_fields'] == ['order_id']
        assert ambiguous['requires_clarification']
        assert set(ambiguous['missing_fields']) == {'amount','date','payment_channel'}
        selected, _ = await send('只处理订单 #EM4001。')
        assert selected['conflict_fields'] == []
        assert set(selected['missing_fields']) == {'amount','date','payment_channel'}
    asyncio.run(scenario())


@pytest.mark.parametrize('switch_text,expect_conflict',[
    ('现在订单号是 #EM5001。',True),
    ('切换到订单 #EM5001。',False),
    ('订单号更正为 #EM5001。',False),
])
def test_real_chat_new_order_never_inherits_old_attributes(chat_chain,switch_text,expect_conflict):
    send, *_ = chat_chain
    async def scenario():
        await send('订单 #EM4001，支付99元，支付宝，2026-10-28。')
        switched, _ = await send(switch_text)
        assert bool(switched['conflict_fields']) == expect_conflict
        assert set(switched['missing_fields']) == {'amount','date','payment_channel'}
        if not expect_conflict:
            assert switched['billing_fields']['fields']['order_id']['values'][0]['value']=='EM5001'
            next_turn, _ = await send('我支付了50元，微信支付。')
            assert next_turn['missing_fields'] == ['date']
            assert next_turn['billing_fields']['fields']['amount']['values'][0]['value']=='50 CNY'
    asyncio.run(scenario())


def test_real_chat_isolates_users_and_conversations(chat_chain):
    send, *_ = chat_chain
    async def scenario():
        await send('订单 #EM4001，支付99元，支付宝。','u1','c1')
        for user,conv in [('u2','c1'),('u1','c2')]:
            isolated, _ = await send('请继续退款。',user,conv)
            assert set(isolated['missing_fields']) == {'order_id','amount','date','payment_channel'}
        original, _ = await send('请继续退款。','u1','c1')
        assert original['missing_fields'] == ['date']
    asyncio.run(scenario())


def test_normalized_currency_does_not_create_false_conflict():
    view=resolve_billing_fields([{'role':'user','content':'订单#EM4001，支付99元。'}], '支付金额是99.00 CNY。')
    assert view['fields']['amount']['status']=='provided'
    assert view['fields']['amount']['values'][0]['source_turns']==[1,2]


def test_current_request_without_view_never_uses_model_channel_as_fact():
    from agents.tools import check_billing_fields
    req=SimpleNamespace(message='申请退款',history=[],entities={'order_id':['UNTRUSTED']})
    result=check_billing_fields(req,{'payment_channel':'支付宝'})
    assert set(result['missing_fields'])=={'order_id','amount','date','payment_channel'}

@pytest.mark.parametrize('conflicting,correction,field,value',[
    ('支付渠道是微信。','支付渠道改成微信。','payment_channel','微信'),
    ('支付时间是2026-10-27。','支付时间更正为2026-10-27。','date','2026-10-27'),
])
def test_real_chat_channel_and_date_conflicts_require_explicit_correction(chat_chain,conflicting,correction,field,value):
    send, *_ = chat_chain
    async def scenario():
        await send('订单 #EM4001，支付99元，支付宝，2026-10-28。')
        conflict, _ = await send(conflicting)
        assert conflict['conflict_fields']==[field]
        corrected, _ = await send(correction)
        assert corrected['missing_fields']==[]
        assert corrected['conflict_fields']==[]
        assert corrected['billing_fields']['fields'][field]['values']==[{'value':value,'source_turns':[3]}]
    asyncio.run(scenario())


def test_real_chat_explicit_switch_accepts_only_new_order_supplied_values(chat_chain):
    send, *_ = chat_chain
    async def scenario():
        await send('订单 #EM4001，支付99元，支付宝，2026-10-28。')
        data, _ = await send('切换到订单 #EM5001，这笔支付50元。')
        assert set(data['missing_fields'])=={'date','payment_channel'}
        assert data['billing_fields']['fields']['amount']['values'][0]['value']=='50 CNY'
    asyncio.run(scenario())


@pytest.mark.parametrize('text',[
    '不知道订单号。金额不是99元。没有用支付宝。',
    '例如订单#EM9999，金额比如99元，不确定支付日期2026-10-28。',
])
def test_negated_unknown_or_example_values_are_not_transaction_facts(text):
    view=resolve_billing_fields([],text)
    assert set(view['missing_fields'])=={'order_id','amount','date','payment_channel'}


def test_explicit_not_x_but_y_correction():
    view=resolve_billing_fields([{'role':'user','content':'订单#EM4001，支付99元，支付宝。'}],
                                '金额不是99元，而是100元。')
    assert view['conflict_fields']==[]
    assert view['fields']['amount']['values']==[{'value':'100 CNY','source_turns':[2]}]


def test_real_chat_switch_without_id_stops_old_scope_until_new_id(chat_chain):
    send, *_ = chat_chain
    async def scenario():
        await send('订单 #EM4001，支付99元，支付宝，2026-10-28。')
        switched, _ = await send('我要换个订单。')
        assert switched['requires_clarification']
        assert set(switched['missing_fields'])=={'order_id','amount','date','payment_channel'}
        pending, _ = await send('这笔支付50元，微信支付。')
        assert pending['requires_clarification']
        assert set(pending['missing_fields'])=={'order_id','date'}
        resolved, _ = await send('新订单号是 #EM5001。')
        assert not resolved['requires_clarification']
        assert resolved['missing_fields']==['date']
        assert resolved['billing_fields']['fields']['amount']['values'][0]['value']=='50 CNY'
    asyncio.run(scenario())

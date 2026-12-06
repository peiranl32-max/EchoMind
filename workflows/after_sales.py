"""Deterministic LangGraph demo with durable pauses and idempotent mock tools.

Only a new, explicitly selected demo directory is used. Single-process service;
an OS file lock rejects another process using the same directory. Existing
conversation memory, agents, business databases and policy KB are untouched.
"""
import hashlib
import json
import re
import sqlite3
import threading
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Dict, List
from typing_extensions import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context

from agents.billing_fields import resolve_billing_fields
from workflows.mock_business import MockBusiness


class WorkflowConflict(ValueError):
    pass


class TaskNotFound(ValueError):
    pass


class State(TypedDict, total=False):
    task_id: str
    user_id: str
    conv_id: str
    messages: List[dict]
    last_request_id: str
    field_view: dict
    missing: List[str]
    conflicts: List[str]
    status: str
    order: dict
    transactions: dict
    mismatches: List[str]
    error: dict
    failed_node: str
    review: dict
    response: str


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _value(field):
    return field['values'][0]['value']


def _absolute_date(value):
    match = re.fullmatch(r'(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?', value)
    if match is None:
        return None
    try:
        return date(*map(int, match.groups())).isoformat()
    except ValueError:
        return None


class AfterSalesWorkflow:
    """Explicit demo service. All mutation methods are serialized per directory."""
    def __init__(self, directory, business=None):
        self.directory = Path(directory).resolve()
        if self.directory.exists() and not (self.directory / 'demo-manifest.json').exists():
            if any(self.directory.iterdir()):
                raise ValueError('Use a new or empty dedicated demo directory')
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.business = business or MockBusiness()
        self._guard = open(self.directory / 'process.lock', 'a+b')
        try:
            if __import__('os').name == 'nt':
                import msvcrt
                self._guard.seek(0)
                self._guard.write(b'0')
                self._guard.flush()
                self._guard.seek(0)
                msvcrt.locking(self._guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            self._guard.close()
            raise WorkflowConflict('Demo directory already in use; run one worker')
        try:
            manifest = {'schema': 'echomind.after-sales.v1', 'simulation': True,
                        'fixture_version': self.business.version}
            marker = self.directory / 'demo-manifest.json'
            if marker.exists() and json.loads(marker.read_text(encoding='utf-8')) != manifest:
                raise ValueError('Incompatible demo storage or fixture version')
            marker.write_text(_json(manifest), encoding='utf-8')
            self.db = sqlite3.connect(self.directory / 'workflow.sqlite', check_same_thread=False, timeout=30)
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.executescript('''
              CREATE TABLE IF NOT EXISTS demo_tasks (
                task_id TEXT PRIMARY KEY, user_id TEXT, conv_id TEXT, revision INTEGER);
              CREATE TABLE IF NOT EXISTS demo_operations (
                task_id TEXT, request_id TEXT, digest TEXT, before_id TEXT, response TEXT,
                PRIMARY KEY(task_id,request_id));
              CREATE TABLE IF NOT EXISTS demo_tools (
                task_id TEXT, node TEXT, digest TEXT, result TEXT,
                PRIMARY KEY(task_id,node,digest));
              CREATE TABLE IF NOT EXISTS demo_attempts (
                task_id TEXT, node TEXT, success INTEGER, error TEXT);
            ''')
            self.db.commit()
            # Saver writes may run in LangGraph background threads. Never share
            # their connection/transaction with application operation receipts.
            self.checkpoint_db = sqlite3.connect(self.directory / 'workflow.sqlite', check_same_thread=False, timeout=30)
            self.saver = SqliteSaver(self.checkpoint_db)
            self.saver.setup()
            self.graph = self._build()
        except Exception:
            if hasattr(self, 'db'):
                self.db.close()
            if hasattr(self, 'checkpoint_db'):
                self.checkpoint_db.close()
            self._guard.close()
            raise

    def close(self):
        with self._lock:
            self.db.close()
            self.checkpoint_db.close()
            self._guard.close()

    @staticmethod
    def _config(task_id):
        return {'configurable': {'thread_id': task_id}, 'recursion_limit': 40}

    def _build(self):
        graph = StateGraph(State)
        for name, node in [('collect', self._collect), ('wait_fields', self._wait_fields),
                           ('lookup_order', self._lookup_order), ('lookup_transactions', self._lookup_transactions),
                           ('assess', self._assess), ('wait_review', self._wait_review),
                           ('wait_retry', self._wait_retry), ('finish', self._finish)]:
            graph.add_node(name, node)
        graph.add_edge(START, 'collect')
        graph.add_conditional_edges('collect', lambda s: 'wait_fields' if s['missing'] or s['conflicts'] else 'lookup_order')
        graph.add_edge('wait_fields', 'collect')
        graph.add_conditional_edges('lookup_order', lambda s: 'wait_retry' if s.get('error') else 'lookup_transactions' if s['order']['found'] else 'finish')
        graph.add_conditional_edges('lookup_transactions', lambda s: 'wait_retry' if s.get('error') else 'assess')
        graph.add_conditional_edges('assess', lambda s: 'wait_review' if s['mismatches'] or len(s['transactions']['transactions']) > 1 else 'finish')
        graph.add_edge('wait_review', 'finish')
        graph.add_conditional_edges('wait_retry', lambda s: s['failed_node'])
        graph.add_edge('finish', END)
        return graph.compile(checkpointer=self.saver)

    def _collect(self, state):
        messages = state['messages']
        view = resolve_billing_fields(messages[:-1], messages[-1]['content'])
        fields = {**view['fields'], 'payment_date': view['date_fields']['payment_date']}
        required = ('order_id', 'amount', 'payment_channel', 'payment_date')
        missing = [key for key in required if fields[key]['status'] == 'missing']
        conflicts = list(dict.fromkeys(view['conflict_fields'] + view['date_conflict_fields']))
        if view['scope_status'] in ('ambiguous', 'awaiting_order') and 'order_id' not in conflicts:
            conflicts.append('order_id')
        payment = fields['payment_date']
        if payment['status'] == 'provided' and not _absolute_date(_value(payment)):
            conflicts.append('payment_date_requires_absolute_valid_date')
        return {'field_view': view, 'missing': missing, 'conflicts': conflicts,
                'status': 'waiting_fields' if missing or conflicts else 'checking', 'error': {}}

    def _wait_fields(self, state):
        payload = interrupt({'kind': 'fields', 'missing': state['missing'],
            'conflicts': state['conflicts'], 'simulation': True,
            'message': '仅补充缺失字段或明确更正冲突；支付日期不能用购买日期替代。'})
        return {'messages': state['messages'] + [{'role': 'user', 'content': payload['message']}],
                'last_request_id': payload['request_id']}

    def _tool(self, state, node, args, handler):
        digest = _hash({'fixture': self.business.version, 'args': args})
        row = self.db.execute('SELECT result FROM demo_tools WHERE task_id=? AND node=? AND digest=?',
                              (state['task_id'], node, digest)).fetchone()
        if row:
            return json.loads(row[0])
        try:
            result = handler()
        except Exception as exc:
            with self.db:
                self.db.execute('INSERT INTO demo_attempts VALUES (?,?,?,?)',
                    (state['task_id'], node, 0, type(exc).__name__))
            raise
        with self.db:
            self.db.execute('INSERT INTO demo_tools VALUES (?,?,?,?)',
                (state['task_id'], node, digest, _json(result)))
            self.db.execute('INSERT INTO demo_attempts VALUES (?,?,?,?)',
                (state['task_id'], node, 1, ''))
        return result

    def _lookup_order(self, state):
        order_id = _value(state['field_view']['fields']['order_id'])
        try:
            row = self._tool(state, 'lookup_order', [state['user_id'], order_id],
                lambda: self.business.lookup_order(state['user_id'], order_id))
            return {'order': row, 'error': {}}
        except Exception as exc:
            return {'status': 'tool_error', 'failed_node': 'lookup_order',
                    'error': {'node': 'lookup_order', 'type': type(exc).__name__}}

    def _lookup_transactions(self, state):
        order_id = state['order']['record']['order_id']
        try:
            row = self._tool(state, 'lookup_transactions', [state['user_id'], order_id],
                lambda: self.business.lookup_transactions(state['user_id'], order_id))
            return {'transactions': row, 'error': {}}
        except Exception as exc:
            return {'status': 'tool_error', 'failed_node': 'lookup_transactions',
                    'error': {'node': 'lookup_transactions', 'type': type(exc).__name__}}

    def _assess(self, state):
        fields = state['field_view']['fields']
        actual = state['order']['record']
        mismatch = [key for key in ('amount', 'payment_channel') if _value(fields[key]) != actual[key]]
        if _absolute_date(_value(state['field_view']['date_fields']['payment_date'])) != actual['payment_date']:
            mismatch.append('payment_date')
        return {'mismatches': mismatch, 'status': 'waiting_review' if mismatch or len(state['transactions']['transactions']) > 1 else 'checking'}

    def _wait_review(self, state):
        payload = interrupt({'kind': 'review', 'simulation': True,
            'mismatches': state['mismatches'], 'transaction_count': len(state['transactions']['transactions']),
            'message': '模拟人工复核：继续或停止本演示；不是退款批准。'})
        review = {'decision': payload['decision'], 'reviewer': payload['reviewer'],
                  'simulation': True, 'refund_approved': False}
        receipt = self._tool(state, 'record_mock_review', review, lambda: review)
        return {'review': receipt, 'last_request_id': payload['request_id']}

    def _wait_retry(self, state):
        payload = interrupt({'kind': 'retry', 'simulation': True, 'error': state['error'],
                             'message': '工具失败，未自动重试；显式确认后仅重试失败节点。'})
        return {'last_request_id': payload['request_id'], 'error': {}, 'status': 'checking'}

    @staticmethod
    def _finish(state):
        if not state['order']['found']:
            text = '模拟数据中未找到该用户的订单；不能据此认定真实订单不存在。'
        elif state.get('review', {}).get('decision') == 'stop':
            text = '模拟人工复核已停止本任务；未执行任何真实业务操作。'
        else:
            count = len(state.get('transactions', {}).get('transactions', []))
            text = f'模拟查询找到订单和{count}笔交易记录。'
            if state.get('mismatches'):
                text += '用户陈述与模拟记录存在差异：' + '、'.join(state['mismatches']) + '。'
            if count > 1:
                text += '多笔交易不直接证明重复扣款，也不要求不同订单号。'
            text += '仅完成演示核验，不代表真实订单核验、退款资格或退款批准。'
        return {'status': 'stopped' if state.get('review', {}).get('decision') == 'stop' else 'completed', 'response': text}

    def _owned(self, task_id, user_id, conv_id):
        row = self.db.execute('SELECT user_id,conv_id,revision FROM demo_tasks WHERE task_id=?', (task_id,)).fetchone()
        if row is None or row[:2] != (user_id, conv_id):
            raise TaskNotFound('Task not found')
        return row[2]

    def _view(self, task_id):
        snapshot = self.graph.get_state(self._config(task_id))
        state = snapshot.values
        interrupts = [i for task in snapshot.tasks for i in task.interrupts]
        rev = self.db.execute('SELECT revision FROM demo_tasks WHERE task_id=?', (task_id,)).fetchone()[0]
        tools = [{'node': node, 'success': bool(ok), 'error_type': error}
                 for node, ok, error in self.db.execute('SELECT node,success,error FROM demo_attempts WHERE task_id=? ORDER BY rowid', (task_id,))]
        pause = {'id': interrupts[0].id, **interrupts[0].value} if interrupts else None
        return {'task_id': task_id, 'revision': rev, 'simulation': True, 'fixture_version': self.business.version,
                'status': state.get('status', 'starting'), 'pause': pause, 'next_nodes': list(snapshot.next),
                'field_view': state.get('field_view', {}), 'order_observation': state.get('order', {}),
                'transaction_observation': state.get('transactions', {}), 'review': state.get('review', {}),
                'error': state.get('error', {}), 'tool_attempts': tools, 'model_calls': 0,
                'refund_executed': False, 'response': state.get('response', '')}

    def get(self, task_id, user_id, conv_id):
        with self._lock:
            self._owned(task_id, user_id, conv_id)
            return self._view(task_id)

    def start(self, *, task_id, user_id, conv_id, request_id, message):
        uuid.UUID(task_id)
        with self._lock:
            row = self.db.execute('SELECT user_id,conv_id FROM demo_tasks WHERE task_id=?', (task_id,)).fetchone()
            if row is None:
                with self.db:
                    self.db.execute('INSERT INTO demo_tasks VALUES (?,?,?,0)', (task_id, user_id, conv_id))
            self._owned(task_id, user_id, conv_id)
            state = {'task_id': task_id, 'user_id': user_id, 'conv_id': conv_id,
                     'messages': [{'role': 'user', 'content': message}], 'last_request_id': request_id}
            return self._apply(task_id, request_id, {'kind': 'start', 'message': message}, state, expected=0)

    def resume(self, *, task_id, user_id, conv_id, request_id, revision, interrupt_id, action, message='', decision='', reviewer=''):
        with self._lock:
            self._owned(task_id, user_id, conv_id)
            payload = {'kind': action, 'message': message, 'decision': decision, 'reviewer': reviewer,
                       'interrupt_id': interrupt_id, 'revision': revision}
            existing = self.db.execute('SELECT digest FROM demo_operations WHERE task_id=? AND request_id=?', (task_id, request_id)).fetchone()
            if existing is None:
                pause = self._view(task_id)['pause']
                if pause is None or pause['id'] != interrupt_id or pause['kind'] != action:
                    raise WorkflowConflict('Stale or incompatible interrupt')
                if action == 'fields' and not message.strip():
                    raise ValueError('A user message is required')
                if action == 'review' and (decision not in ('continue', 'stop') or not reviewer.strip()):
                    raise ValueError('Review requires continue/stop and a demo reviewer')
                if action not in ('fields', 'review', 'retry'):
                    raise ValueError('Unknown resume action')
            command = Command(resume={**payload, 'request_id': request_id})
            return self._apply(task_id, request_id, payload, command, expected=revision)

    def _apply(self, task_id, request_id, payload, command, expected):
        digest = _hash(payload)
        record = self.db.execute('SELECT digest,before_id,response FROM demo_operations WHERE task_id=? AND request_id=?', (task_id, request_id)).fetchone()
        config = self._config(task_id)
        snapshot = self.graph.get_state(config)
        checkpoint = (snapshot.config or {}).get('configurable', {}).get('checkpoint_id')
        if record:
            if record[0] != digest:
                raise WorkflowConflict('Request id reused with different input')
            if record[2] is not None:
                return json.loads(record[2])
            # A crash after checkpoint but before receipt must not replay completed nodes.
            if checkpoint != record[1]:
                if snapshot.values.get('last_request_id') != request_id:
                    raise WorkflowConflict('Uncertain incomplete operation; inspect checkpoint before proceeding')
                if snapshot.next and not any(task.interrupts for task in snapshot.tasks):
                    command = None
                else:
                    return self._commit_response(task_id, request_id)
        else:
            rev = self.db.execute('SELECT revision FROM demo_tasks WHERE task_id=?', (task_id,)).fetchone()[0]
            if rev != expected:
                raise WorkflowConflict('Stale task revision')
            if self.db.execute('SELECT 1 FROM demo_operations WHERE task_id=? AND response IS NULL', (task_id,)).fetchone():
                raise WorkflowConflict('An incomplete operation must be recovered with its original request id')
            with self.db:
                self.db.execute('INSERT INTO demo_operations VALUES (?,?,?,?,NULL)', (task_id, request_id, digest, checkpoint))
        with tracing_context(enabled=False):
            self.graph.invoke(command, config, durability='sync')
        return self._commit_response(task_id, request_id)

    def _commit_response(self, task_id, request_id):
        with self.db:
            self.db.execute('UPDATE demo_tasks SET revision=revision+1 WHERE task_id=?', (task_id,))
            result = self._view(task_id)
            self.db.execute('UPDATE demo_operations SET response=? WHERE task_id=? AND request_id=?', (_json(result), task_id, request_id))
        return result

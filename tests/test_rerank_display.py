"""Verify the actual rerank prompt and original-record mapping without network I/O."""
import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from echomind_tools.tool_manager import MCPToolManager


def manager_with_reply(reply='[1,0]', error=None):
    calls = []
    class Messages:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if error:
                raise error
            return SimpleNamespace(content=[SimpleNamespace(type='text', text=reply)])
    manager = MCPToolManager.__new__(MCPToolManager)
    manager._client = SimpleNamespace(messages=Messages())
    manager._model = 'offline-fake'
    return manager, calls


def displays(calls):
    prompt = calls[0]['messages'][0]['content']
    lines = prompt.split('检索结果:\n', 1)[1].split('\n\n返回格式', 1)[0].splitlines()
    return [(int(line.split('. ', 1)[0]), json.loads(line.split('. ', 1)[1])) for line in lines]


def test_actual_prompt_has_independent_budgets_and_original_record_mapping():
    text = '正文含审核1–3工作日，到账5–7工作日。' * 30
    items = [
        {'id': 'ID_SECRET_SENTINEL' * 1000, 'metadata': {'arbitrary': 'META_SENTINEL' * 1000},
         'title': '题' * 1000, 'source': '源' * 1000, 'content': text, 'score': .2},
        {'id': 'short', 'title': 'short', 'source': 'short', 'content': text, 'score': .9},
        {'id': 'third', 'content': 'third', 'extra': {'keep': True}},
    ]
    before = copy.deepcopy(items)
    manager, calls = manager_with_reply()
    result = asyncio.run(manager._rerank('q', items, 2))
    shown = displays(calls)
    assert [index for index, _ in shown] == [0, 1, 2]
    assert shown[0][1]['content'] == shown[1][1]['content'] == text[:200]
    assert len(shown[0][1]['title']) == 80
    assert len(shown[0][1]['source']) == 120
    assert set(shown[0][1]) == {'title', 'source', 'content'}
    assert 'ID_SECRET_SENTINEL' not in calls[0]['messages'][0]['content']
    assert 'META_SENTINEL' not in calls[0]['messages'][0]['content']
    assert result[0] is items[1] and result[1] is items[0]
    assert items == before
    assert result[1]['metadata'] == before[0]['metadata']


@pytest.mark.parametrize('reply,error', [
    ('', RuntimeError('offline simulated failure')),
    ('not json', None),
    ('["bad index"]', None),
])
def test_actual_rerank_failure_preserves_original_records(reply, error):
    manager, calls = manager_with_reply(reply, error)
    items = [{'id': str(i), 'content': 'text', 'metadata': {'full': i}} for i in range(3)]
    result = asyncio.run(manager._rerank('q', items, 2))
    assert len(calls) == 1
    assert len(result) == 2
    assert result[0] is items[0] and result[1] is items[1]


def test_clean_then_truncate_preserves_unicode_and_escapes_newlines():
    manager, calls = manager_with_reply('[0]')
    text = '\ud800' * 20 + '中\n😀' * 100
    items = [{'content': text}, {'content': 'other'}]
    result = asyncio.run(manager._rerank('q', items, 1))
    shown = displays(calls)[0][1]
    assert shown['content'] == ('中\n😀' * 100)[:200]
    assert result[0] is items[0]


def test_missing_content_does_not_serialize_metadata_as_body():
    manager, calls = manager_with_reply('[0]')
    items = [{'id': 'id', 'metadata': {'source': 'manual', 'title': 'title', 'noise': 'excluded'}}, 'plain text']
    asyncio.run(manager._rerank('q', items, 1))
    shown = displays(calls)
    assert shown[0][1] == {'title': 'title', 'source': 'manual', 'content': ''}
    assert shown[1][1]['content'] == 'plain text'


def test_small_candidate_list_keeps_existing_no_model_path():
    manager, calls = manager_with_reply()
    items = [{'content': 'text', 'metadata': {'keep': 'full'}}]
    result = asyncio.run(manager._rerank('q', items, 2))
    assert result is items
    assert calls == []

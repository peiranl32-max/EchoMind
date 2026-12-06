"""Offline tests execute the real rewrite/call/merge/rerank path with fake I/O."""
import asyncio
from types import SimpleNamespace

import pytest

from echomind_tools.tool_manager import MCPToolManager, Tool


@pytest.mark.parametrize('first,second,expected', [
    ({'id': 'a', 'score': .1}, {'id': 'a', 'score': .9}, 1),
    ({'id': 'a', 'title': 'same'}, {'id': 'b', 'title': 'same'}, 2),
    ({'source': 'a'}, {'source': 'b'}, 2),
    ({'id': 'a', 'source': 'a'}, {'id': 'a', 'source': 'b'}, 2),
    ({'score': .1}, {'score': .9, 'distance': .2, 'rank': 1}, 1),
    ({'chunk': 0}, {'chunk': 1}, 2),
    ({'metadata': {'source': 'a'}}, {'metadata': {'source': 'b'}}, 2),
    ({'metadata': {'chunk_index': 0}}, {'metadata': {'chunk_index': 1}}, 2),
    ({'content': 'one'}, {'content': 'two'}, 2),
    ({'content': ''}, {'content': ''}, 2),
])
def test_real_multi_query_pipeline(first, second, expected):
    first = {'title': 'same', 'content': 'same text', **first}
    second = {'title': 'same', 'content': 'same text', **second}
    calls, recalls = [], []

    class Messages:
        async def create(self, **kwargs):
            calls.append(kwargs)
            # Actual rewrite parser and actual rerank parser execute.
            text = '["alternative"]' if len(calls) == 1 else '[0, 1]'
            return SimpleNamespace(content=[SimpleNamespace(type='text', text=text)])

    manager = MCPToolManager.__new__(MCPToolManager)
    manager._client = SimpleNamespace(messages=Messages())
    manager._model = 'offline-fake'
    manager._tools, manager._cache = {}, {}

    async def handler(params, context):
        recalls.append(params['query'])
        # Complete in reverse order to check gather retains query order.
        if params['query'] == 'original':
            await asyncio.sleep(.001)
        return [first if params['query'] == 'original' else second]

    manager.register(Tool('search', '', handler, {}, supports_rerank=True))
    result = asyncio.run(manager.search_with_rewrite('search', 'original', top_k=1))
    assert result.success
    assert recalls == ['original', 'alternative']
    assert result.data == [first]
    assert result.data[0] is first  # First score and complete payload retained, not highest score.
    assert len(calls) == (1 if expected == 1 else 2)
    if expected == 2:
        assert '1. ' in calls[1]['messages'][0]['content']
    assert manager._tools['search'].stats.success == 2


def test_unknown_items_are_not_collapsed():
    assert MCPToolManager._retrieval_identity('text') is None
    assert MCPToolManager._retrieval_identity({'score': .5}) is None


def test_knowledge_search_exposes_persisted_block_id_without_writes():
    from echomind_tools.knowledge_base import KnowledgeBase

    class Collection:
        def query(self, **kwargs):
            assert kwargs == {'query_texts': ['q'], 'n_results': 5}
            return {'ids': [['stable-id']], 'documents': [['text']],
                    'metadatas': [[{'title': 'title', 'chunk_index': 2, 'source': 'manual-a'}]],
                    'distances': [[.2]]}

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._collection = Collection()
    result = kb.search('q')[0]
    assert result['id'] == 'stable-id'
    assert result['source'] == 'manual-a'
    assert result['chunk'] == 2
    assert result['metadata']['source'] == 'manual-a'
    assert result['score'] == .8

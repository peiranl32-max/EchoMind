"""Offline subprocess fixture: real MCP transport, no model/database constructors."""
import asyncio
import os
import sys
from pathlib import Path

from echomind_tools.stdio_server import serve


async def search(params, context):
    query = params['query']
    if query == 'offline-error':
        raise RuntimeError('private backend diagnostic must not escape')
    if query == 'offline-crash':
        os._exit(2)
    if query == 'offline-slow':
        await asyncio.sleep(10)
    return [{'id':'block-1', 'source':'fixture/doc-a', 'title':'退款政策',
             'content':'冻结测试资料，不是新增业务政策。',
             'metadata':{'chunk_index':0}, 'score':.9 if query=='退款' else .8}]


if __name__ == '__main__':
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(str(os.getpid()), encoding='ascii')
    asyncio.run(serve(search))

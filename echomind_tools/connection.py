"""Business lifespan owns MCP initialization and shutdown in the same task."""
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path


def backend_name():
    name = os.getenv('ECHOMIND_KNOWLEDGE_BACKEND', 'local').strip().lower()
    if name not in ('local', 'mcp-stdio'):
        raise ValueError('ECHOMIND_KNOWLEDGE_BACKEND must be local or mcp-stdio')
    return name


def server_parameters(*, chroma_host=None, chroma_port=None, hospital_guides=False):
    try:
        from mcp import StdioServerParameters
    except ImportError as exc:
        raise RuntimeError('Standard MCP requires requirements/requirements-mcp.txt') from exc
    # Do not inherit API keys, user history or arbitrary command configuration.
    env = {key: os.environ[key] for key in ('CHROMA_HOST', 'CHROMA_PORT') if key in os.environ}
    if chroma_host is not None:
        env['CHROMA_HOST'] = chroma_host
    if chroma_port is not None:
        env['CHROMA_PORT'] = str(chroma_port)
    if not env.get('CHROMA_HOST', '').strip():
        raise ValueError('CHROMA_HOST is required for mcp-stdio; no local fallback')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    # The same project/runtime roots, not the parent's entire environment.
    env['PYTHONPATH'] = os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p)
    args = ['-B', '-m', 'echomind_tools.stdio_server']
    if hospital_guides:
        args.append('--hospital-guides')
    return StdioServerParameters(command=sys.executable, args=args,
        cwd=str(Path(__file__).resolve().parent.parent), env=env)


@asynccontextmanager
async def knowledge_backend():
    if backend_name() == 'local':
        from echomind_tools.knowledge_base import KnowledgeBase
        kb = KnowledgeBase(chroma_host=os.getenv('CHROMA_HOST', 'chromadb'),
            chroma_port=int(os.getenv('CHROMA_PORT', '8000')),
            chroma_path=os.getenv('CHROMA_PERSIST_DIRECTORY', '/app/data/chroma'))
        logging.getLogger(__name__).info('知识库已加载: %s 个文档片段', await kb.doc_count_async())
        yield kb.search_handler
    else:
        from echomind_tools.stdio_client import connect_stdio
        timeout = float(os.getenv('ECHOMIND_MCP_TIMEOUT_S', '10'))
        async with connect_stdio(server_parameters(), timeout) as client:
            yield client.search_handler

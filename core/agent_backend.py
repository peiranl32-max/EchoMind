"""Optional model backend selection; native mode has no LangChain imports."""
import os


def agent_backend_name() -> str:
    name = os.getenv('ECHOMIND_AGENT_BACKEND', 'native').strip().lower()
    if name not in ('native', 'langchain'):
        raise ValueError('ECHOMIND_AGENT_BACKEND must be native or langchain')
    return name


def make_agent_backend(sdk, name):
    if name == 'native':
        return sdk.messages
    if name != 'langchain':
        raise ValueError('Unknown Agent backend')
    try:
        from core.langchain_backend import LangChainAgentBackend
    except ImportError as exc:
        raise RuntimeError('LangChain backend requires requirements/requirements-langchain.txt') from exc
    return LangChainAgentBackend(sdk)

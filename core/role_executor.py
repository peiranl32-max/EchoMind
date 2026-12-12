"""Per-role execution switches, with optional imports only when selected."""
import os


def role_executor_name(role):
    if role not in ('billing', 'technical'):
        raise ValueError('Expected billing or technical executor')
    variable = f'ECHOMIND_{role.upper()}_EXECUTOR'
    name = os.getenv(variable, 'native').strip().lower()
    if name not in ('native', 'langchain'):
        raise ValueError(f'{variable} must be native or langchain')
    return name


def role_runner():
    try:
        from agents.langchain_runtime import run_agent
    except ImportError as exc:
        raise RuntimeError('LangChain role executor requires requirements/requirements-agent-runtime.txt') from exc
    return run_agent

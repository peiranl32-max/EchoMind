"""General-only executor switch; native startup does not import LangChain."""
import os


def general_executor_name():
    name = os.getenv('ECHOMIND_GENERAL_EXECUTOR', 'native').strip().lower()
    if name not in ('native', 'langchain'):
        raise ValueError('ECHOMIND_GENERAL_EXECUTOR must be native or langchain')
    return name


def general_runner():
    try:
        from agents.general_langchain import run_general
    except ImportError as exc:
        raise RuntimeError('General LangChain executor requires requirements/requirements-agent-runtime.txt') from exc
    return run_general

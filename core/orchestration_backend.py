"""Optional orchestration backend; native requires no graph imports."""
import os


def backend_name():
    value = os.getenv('ECHOMIND_ORCHESTRATOR_BACKEND', 'native').strip().lower()
    if value not in ('native', 'langgraph'):
        raise ValueError('ECHOMIND_ORCHESTRATOR_BACKEND must be native or langgraph')
    return value


def graph_runner():
    try:
        from agents.graph_orchestrator import run_graph
    except ImportError as exc:
        raise RuntimeError('LangGraph orchestration requires requirements/requirements-agent-runtime.txt') from exc
    return run_graph

"""Compatibility entry point for the General-only executor configuration."""
from agents.langchain_runtime import (
    create_agent, EchoMindAgentMiddleware as EchoMindGeneralMiddleware,
    _structured_tool, run_agent,
)


async def run_general(agent, req):
    return await run_agent(agent, req, factory=create_agent)

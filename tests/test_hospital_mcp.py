"""Replay synthetic hospital guides over a real stdio MCP subprocess."""

import asyncio
import os
import sys
from pathlib import Path

from mcp import StdioServerParameters
import pytest

from echomind_tools.connection import server_parameters
from echomind_tools.protocol import MCPToolError, TOOL_NAME
from echomind_tools.stdio_client import connect_stdio
from workflows.hospital_navigation import HospitalGuideUnavailable, HospitalMCPGuideSearch


def test_bookings_use_the_fixed_read_only_mcp_contract(tmp_path):
    script = tmp_path / "mcp_hospital_fixture.py"
    script.write_text(
        r"""
import asyncio
from echomind_tools.stdio_server import serve
from workflows.hospital_navigation import HospitalGuideSearch

class FrozenKnowledge:
    async def search_handler(self, params, context):
        docs = HospitalGuideSearch.seed_documents()
        if params["query"] == "退号":
            return [doc for doc in docs if doc["title"] == "初诊与演示须知"]
        if params["query"] == "改期" or params["query"].startswith("已确认预约改期\n"):
            return [{"title": ["无效标题类型"], "content": "无效的指南"},
                    {"title": "已确认预约改期", "content": "篡改的指南"},
                    *[doc for doc in docs if doc["title"] == "初诊与演示须知"]]
        return [doc for doc in docs if doc["content"] == params["query"]]

asyncio.run(serve(HospitalGuideSearch(FrozenKnowledge()).search_handler))
""",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[1]
    params = StdioServerParameters(command=sys.executable, args=["-B", str(script)], cwd=root,
                                   env={"PYTHONPATH": os.pathsep.join([str(root), *(p for p in sys.path if p)])})

    async def scenario():
        async with connect_stdio(params) as client:
            guides = HospitalMCPGuideSearch(client)
            assert guides.protocol_version
            listed = await client.session.list_tools()
            assert [tool.name for tool in listed.tools] == [TOOL_NAME]
            assert listed.tools[0].annotations.readOnlyHint is True
            reply = await guides.retrieve_with_evidence("怎么退号？我的就诊人编号是 sample-private-id")
            assert [item["id"] for item in reply.citations] == ["cancel"]
            assert reply.query_count == 2 and reply.reranked
            local_rewrite = await guides.retrieve_with_evidence("院区报到")
            model_rewrite = await guides.retrieve_with_evidence("院区报到", model_order=("visit", "navigation"))
            assert [item["id"] for item in local_rewrite.citations] == ["navigation"]
            assert [item["id"] for item in model_rewrite.citations] == ["visit"]
            assert not local_rewrite.model_reranked and model_rewrite.model_reranked
            anchored = await guides.retrieve_with_evidence("我的就诊人编号是 sample-private-id", "availability")
            assert [item["id"] for item in anchored.citations] == ["availability"]
            assert anchored.query_count == 1 and not anchored.reranked
            with pytest.raises(HospitalGuideUnavailable, match="未找到可核验"):
                await guides.retrieve("我想改期")
            with pytest.raises(MCPToolError, match="mcp_tool_error"):
                await client.search_handler({"query": "退号 sample-private-id"})
            assert (await client.session.call_tool("cancel_booking", arguments={})).isError

    asyncio.run(scenario())


def test_hospital_mcp_launch_uses_its_own_chroma_settings(monkeypatch):
    monkeypatch.setenv("CHROMA_HOST", "general-knowledge-host")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-placeholder")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-placeholder")
    monkeypatch.setenv("ECHOMIND_HOSPITAL_DEEPSEEK_KEY_FILE", "/private/key")
    params = server_parameters(chroma_host="hospital-knowledge-host", chroma_port=8124, hospital_guides=True)
    assert params.args == ["-B", "-m", "echomind_tools.stdio_server", "--hospital-guides"]
    assert params.env["CHROMA_HOST"] == "hospital-knowledge-host"
    assert params.env["CHROMA_PORT"] == "8124"
    assert set(params.env) == {"CHROMA_HOST", "CHROMA_PORT", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"}

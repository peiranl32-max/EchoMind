"""Official SDK stdio client, scoped to one configured read-only server."""
import asyncio
import json
import math
from contextlib import asynccontextmanager

from echomind_tools.protocol import TOOL_NAME, INPUT_SCHEMA, MCPToolError, validate_results


class KnowledgeMCPClient:
    def __init__(self, session, timeout_s=10):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('MCP timeout must be positive')
        self.session, self.timeout_s, self.available = session, timeout_s, True
        self.protocol_version = None

    async def _request(self, operation):
        if not self.available:
            operation.close()
            raise MCPToolError('mcp_connection_unavailable')
        try:
            return await asyncio.wait_for(operation, self.timeout_s)
        except asyncio.CancelledError:
            self.available = False
            raise
        except Exception as exc:
            self.available = False
            code = 'mcp_timeout' if isinstance(exc, asyncio.TimeoutError) else 'mcp_transport_error'
            raise MCPToolError(code) from None

    async def initialize(self):
        result = await self._request(self.session.initialize())
        if result.capabilities.tools is None:
            raise MCPToolError('mcp_tools_capability_missing')
        self.protocol_version = result.protocolVersion
        tools = []; cursor = None; seen = set()
        for _ in range(20):
            page = await self._request(self.session.list_tools(cursor=cursor))
            tools.extend(page.tools)
            cursor = page.nextCursor
            if not cursor:
                break
            if cursor in seen:
                raise MCPToolError('mcp_invalid_discovery_cursor')
            seen.add(cursor)
        else:
            raise MCPToolError('mcp_discovery_page_limit')
        matches = [tool for tool in tools if tool.name == TOOL_NAME]
        if len(matches) != 1 or matches[0].inputSchema != INPUT_SCHEMA:
            raise MCPToolError('mcp_knowledge_contract_mismatch')
        # Never expose server-supplied descriptions or unapproved tools to the model.

    async def search_handler(self, params, context=None):
        from jsonschema import validate, ValidationError
        try:
            validate(params, INPUT_SCHEMA)
        except ValidationError:
            raise MCPToolError('mcp_invalid_arguments') from None
        result = await self._request(self.session.call_tool(TOOL_NAME, arguments=params))
        if result.isError:
            raise MCPToolError('mcp_tool_error')
        data = result.structuredContent
        if data is None:
            # Older conforming servers can return JSON in a single text block.
            if len(result.content) != 1 or result.content[0].type != 'text':
                raise MCPToolError('mcp_invalid_result')
            try:
                data = json.loads(result.content[0].text)
            except (ValueError, TypeError):
                raise MCPToolError('mcp_invalid_result') from None
        return validate_results(data)


@asynccontextmanager
async def connect_stdio(parameters, timeout_s=10):
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            client = KnowledgeMCPClient(session, timeout_s)
            try:
                await client.initialize()
                yield client
            finally:
                client.available = False

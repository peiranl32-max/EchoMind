"""Standard MCP server. stdout is reserved exclusively for SDK JSON-RPC framing."""
import argparse
import asyncio
import logging
import os

from echomind_tools.protocol import TOOL_NAME, INPUT_SCHEMA, OUTPUT_SCHEMA, validate_results


def create_server(search_handler):
    from mcp.server.lowlevel import Server
    from mcp.types import Tool, ToolAnnotations, CallToolResult, TextContent
    server = Server('echomind-knowledge')

    @server.list_tools()
    async def list_tools():
        return [Tool(name=TOOL_NAME, description='Read-only EchoMind knowledge retrieval',
                     inputSchema=INPUT_SCHEMA, outputSchema=OUTPUT_SCHEMA,
                     annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                                 idempotentHint=True, openWorldHint=False))]

    @server.call_tool()
    async def call_tool(name, arguments):
        if name != TOOL_NAME:
            return CallToolResult(isError=True, content=[TextContent(type='text', text='unknown_tool')])
        try:
            results = await search_handler(arguments, None)
            validate_results({'results': results})
            return {'results': results}
        except asyncio.CancelledError:
            raise
        except Exception:
            # No provider errors, database addresses, user data, or tracebacks on stdout.
            return CallToolResult(isError=True, content=[TextContent(type='text', text='knowledge_search_failed')])

    return server


async def serve(search_handler):
    from mcp.server.stdio import stdio_server
    server = create_server(search_handler)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


async def main(*, hospital_guides=False):
    # Does not load dotenv, construct an LLM client, create a collection or seed documents.
    from echomind_tools.knowledge_base import KnowledgeBase
    host = os.environ.get('CHROMA_HOST', '').strip()
    if not host:
        raise RuntimeError('CHROMA_HOST is required for the read-only MCP server')
    port = int(os.getenv('CHROMA_PORT', '8000'))
    if hospital_guides:
        from workflows.hospital_navigation import HospitalGuideSearch

        guides = HospitalGuideSearch.open(host=host, port=port, readonly=True)
        await serve(guides.search_handler)
    else:
        kb = KnowledgeBase.connect_readonly(host, port)
        await serve(kb.search_handler)


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--hospital-guides', action='store_true')
    asyncio.run(main(hospital_guides=parser.parse_args().hospital_guides))

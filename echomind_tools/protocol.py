"""Fixed, read-only MCP contract; no user-controlled commands or tool discovery prompts."""
TOOL_NAME = 'knowledge_search'
INPUT_SCHEMA = {
    'type': 'object',
    'properties': {'query': {'type': 'string', 'minLength': 1},
                   'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 20}},
    'required': ['query'], 'additionalProperties': False,
}
OUTPUT_SCHEMA = {'type': 'object', 'properties': {
    'results': {'type': 'array', 'items': {'type': 'object'}}},
    'required': ['results'], 'additionalProperties': False}


class MCPToolError(RuntimeError):
    """Safe, stable local error; remote diagnostics are not exposed to users."""


def validate_results(value):
    if not isinstance(value, dict) or set(value) != {'results'}:
        raise MCPToolError('mcp_invalid_result')
    records = value['results']
    if not isinstance(records, list) or any(not isinstance(x, dict) or
            not isinstance(x.get('content'), str) for x in records):
        raise MCPToolError('mcp_invalid_result')
    return records

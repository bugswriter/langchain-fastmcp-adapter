"""Adapter logic for converting MCP tools to LangChain tools."""

from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from mcp.types import CallToolResult
from mcp.types import Tool as MCPTool


def _process_call_tool_result(result: CallToolResult) -> Any:
    """
    Processes the result from a FastMCP tool call, prioritizing structured data.
    """
    if result.data is not None:
        return result.data

    if result.content and hasattr(result.content[0], "text"):
        all_text = " ".join(
            [c.text for c in result.content if hasattr(c, "text")]
        )
        return all_text

    return "Tool executed successfully but returned no clear output."


def convert_mcp_tool_to_langchain_tool(
    client: Client, tool: MCPTool
) -> BaseTool:
    """
    Converts a single MCP tool definition into a LangChain StructuredTool.
    """

    async def _tool_executor(**kwargs: Any) -> Any:
        """The coroutine that LangChain will invoke to run the tool."""
        try:
            result = await client.call_tool(tool.name, kwargs)
            return _process_call_tool_result(result)
        except ToolError as e:
            raise ToolException(f"Error from tool '{tool.name}': {e}") from e

    # THE FIX: We must pass the async function to the 'coroutine' parameter.
    # This is what solves the "was never awaited" RuntimeWarning.
    return StructuredTool.from_function(
        coroutine=_tool_executor,  # <--- THIS IS THE CRITICAL FIX
        name=tool.name,
        description=tool.description,
        args_schema=tool.inputSchema,
    )

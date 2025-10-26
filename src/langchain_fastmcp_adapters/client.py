"""A robust, single-server client for FastMCP."""

from __future__ import annotations

from types import TracebackType
from typing import Any, Awaitable, Callable

# --- Core FastMCP Imports ---
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
# -----------------------------

from langchain_core.documents.base import Blob
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool

from .prompts import convert_mcp_prompt_to_langchain_messages
from .resources import convert_mcp_resource_to_langchain_blob
from .tools import convert_mcp_tool_to_langchain_tool


class LangchainFastMCPClient:
    """
    A LangChain-compatible adapter for a single FastMCP streamable HTTP server.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        progress_handler: Callable[..., Awaitable[None]] | None = None,
        # --- THE FIX: Add log_handler to the __init__ signature ---
        log_handler: Callable[..., Awaitable[None]] | None = None,
        # --------------------------------------------------------
    ) -> None:
        """
        Initializes the client by creating an explicit transport configuration.

        Args:
            url: The full URL of the MCP server's endpoint.
            headers: Optional dictionary of HTTP headers for authentication.
            progress_handler: An async function to handle progress notifications.
            log_handler: An async function to handle server log messages.
        """
        transport = StreamableHttpTransport(url=url, headers=headers)

        # --- THE FIX: Pass the log_handler to the underlying fastmcp.Client ---
        self.client = Client(
            transport,
            progress_handler=progress_handler,
            log_handler=log_handler,
        )
        # -------------------------------------------------------------------

    async def get_tools(self) -> list[BaseTool]:
        """Loads all tools from the connected server."""
        mcp_tools = await self.client.list_tools()
        return [
            convert_mcp_tool_to_langchain_tool(self.client, tool) for tool in mcp_tools
        ]
    
    async def get_resources(self, resource_uri: str) -> list[Blob]:
        """Reads a resource from the server."""
        contents_result = await self.client.read_resource(resource_uri)
        return [
            convert_mcp_resource_to_langchain_blob(resource_uri, content)
            for content in contents_result
        ]

    async def __aenter__(self) -> LangchainFastMCPClient:
        """Starts the underlying FastMCP client connection."""
        await self.client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stops the underlying FastMCP client connection."""
        await self.client.__aexit__(exc_type, exc_val, exc_tb)

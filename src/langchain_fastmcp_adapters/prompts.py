"""Adapter for converting MCP prompts to LangChain messages."""

from langchain_core.messages import AIMessage, HumanMessage
from mcp.types import GetPromptResult, PromptMessage


def _convert_message(message: PromptMessage) -> HumanMessage | AIMessage:
    """Converts a single MCP prompt message to a LangChain message."""
    if message.content.type == "text":
        if message.role == "user":
            return HumanMessage(content=message.content.text)
        if message.role == "assistant":
            return AIMessage(content=message.content.text)
        raise ValueError(f"Unsupported prompt message role: {message.role}")
    raise ValueError(f"Unsupported prompt message content type: {message.content.type}")


def convert_mcp_prompt_to_langchain_messages(
    prompt_result: GetPromptResult,
) -> list[HumanMessage | AIMessage]:
    """Converts an MCP GetPromptResult to a list of LangChain messages."""
    return [_convert_message(message) for message in prompt_result.messages]

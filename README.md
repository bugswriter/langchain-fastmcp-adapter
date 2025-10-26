# LangChain FastMCP Adapters

A simple, modern adapter library to connect [FastMCP](https://anthropic-labs.github.io/fastmcp/introduction) servers with [LangChain](https://github.com/langchain-ai/langchain) applications.

This library provides a high-level client that makes it easy to load tools from one or more FastMCP servers and use them directly in LangChain agents and graphs. It also supports advanced features like progress notifications and server-side logging.

## Features

-   **Multi-Server Support**: Connect to multiple FastMCP servers simultaneously.
-   **Simple Tool Loading**: Load all remote tools with a single async call.
-   **Async Context Management**: Manages server connection lifecycles automatically.
-   **Progress & Logging**: Built-in support for FastMCP's progress and logging handlers.
-   **Minimal & Modern**: Built on top of the `fastmcp` client for a clean, async-first experience.

## Installation

```bash
pip install langchain-fastmcp-adapters

# --- Required Installations ---
# uv pip install langchain langchain-google-genai langgraph

import asyncio
import getpass
import os
from typing import List

from langchain_core.tools import BaseTool
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

# --- THE FIX: Import the LogMessage type from fastmcp ---
from fastmcp.client.logging import LogMessage
# --------------------------------------------------------

from langchain_fastmcp_adapters import LangchainFastMCPClient

# --- 1. CONFIGURE YOUR SERVER HERE ---
SERVER_URL = "http://127.0.0.1:8000/mcp"
AUTH_TOKEN = "Bearer RANDOM_BEARER_TOKEN_12345XYZ"
# ------------------------------------

# --- 2. DEFINE THE HANDLERS ---
async def handle_progress(progress: float, total: float | None, message: str | None) -> None:
    """A simple handler to print progress updates to the console."""
    if total:
        percentage = (progress / total) * 100
        bar = "#" * int(percentage / 5)
        print(f"\rTool Progress: [{bar:<20}] {percentage:.1f}% - {message or ''}", end="", flush=True)
    else:
        print(f"\rTool Progress: {message or 'Working...'}", end="", flush=True)

# --- THE FIX: Update the handler to accept a LogMessage object ---
async def handle_server_logs(message: LogMessage) -> None:
    """
    A custom handler to correctly process the LogMessage object from fastmcp.
    """
    # The actual log content is inside the `.data` attribute of the message.
    log_content = message.data.get('msg', 'No message content')
    
    # We can also use the log level for better formatting.
    level = message.level.upper()
    
    print(f"\n[Server Log - {level}]: {log_content}")
# -------------------------------------------------------------

async def main():
    """Main function to run the chatbot."""
    print(f"--- Preparing to connect to MCP server at {SERVER_URL} ---")

    client = LangchainFastMCPClient(
        url=SERVER_URL,
        headers={"Authorization": AUTH_TOKEN},
        progress_handler=handle_progress,
        log_handler=handle_server_logs,
    )

    try:
        async with client:
            print("\n✅ Connection successful. Loading tools...")
            mcp_tools = await client.get_tools()

            if not mcp_tools:
                print("⚠️ Warning: No tools found on the server. Halting.")
                return

            print(f"✅ Successfully loaded {len(mcp_tools)} tool(s):")
            for tool in mcp_tools:
                print(f"  - {tool.name}: {tool.description}")

            print("\n--- Creating Agent with Google Gemini ---")
            if "GOOGLE_API_KEY" not in os.environ:
                os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google AI API Key: ")

            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
            agent_executor = create_agent(llm, mcp_tools)

            print("\n✅ Agent is ready! You can now start the conversation.")
            print("   Type 'exit' or 'quit' to end.")

            conversation_history: List[BaseMessage] = []
            while True:
                user_query = input("\nYou: ")
                if not user_query or user_query.lower() in ["exit", "quit"]:
                    print("Session ended. Goodbye!")
                    break

                print("Agent is thinking...", end="", flush=True)

                result = await agent_executor.ainvoke(
                    {"messages": conversation_history + [HumanMessage(content=user_query)]}
                )
                print("\r" + " " * 80 + "\r", end="")
                
                conversation_history = result["messages"]
                final_answer = conversation_history[-1].content
                print(f"Agent: {final_answer}")

    except KeyboardInterrupt:
        print("\nConversation interrupted. Goodbye!")
    except Exception as e:
        print(f"\n❌ An error occurred during connection or runtime.")
        print(f"   Details: {e}")


if __name__ == "__main__":
    print("Reminder: Your library code is correct. No re-install needed.")
    asyncio.run(main())

import asyncio
import os
import getpass
from typing import List

# --- LangChain Core Imports ---
from langchain_core.messages import BaseMessage, HumanMessage

# --- LangChain Integration Imports ---
# Using LangGraph for a robust, pre-built agent is a modern best practice.
from langgraph.prebuilt import create_react_agent
# ** CHANGED: Import the Google LLM class **
from langchain_google_genai import ChatGoogleGenerativeAI

# --- Our New Adapter Library ---
# Import the client from the library we just created.
from langchain_fastmcp_adapters import MultiServerFastMCPClient

# --- Configuration ---
# The URL of your running MCP server.
SERVER_URL = "http://localhost:9000/grunge/mcp"
# The bearer token for authorization.
AUTH_TOKEN = "Bearer RANDOM_BEARER_TOKEN_12345XYZ"


async def get_mcp_tools():
    """
    Connects to the Grunge MCP server using the new FastMCP adapter
    and retrieves the available LangChain tools.
    
    Returns:
        A list of LangChain tool objects.
    """
    print(f"Attempting to connect to MCP server at {SERVER_URL}...")

    # Configure the client to connect to your server.
    servers = {
        "grunge_server": {
            "transport": "streamable_http",
            "url": SERVER_URL,
            "headers": {
                "Authorization": AUTH_TOKEN,
            },
        }
    }

    try:
        async with MultiServerFastMCPClient(servers) as client:
            tools = await client.get_tools()

            if not tools:
                print("⚠️ Warning: No tools found on the server.")
                return []

            print(f"\n✅ Successfully loaded {len(tools)} tool(s) from the server:")
            for tool in tools:
                print(f"  - Found Tool: {tool.name} | Description: '{tool.description}'")
            
            return tools

    except Exception as e:
        print(f"\n❌ ERROR: Failed to connect or load tools from {SERVER_URL}.")
        print(f"   Please ensure your MCP server is running and accessible.")
        print(f"   Details: {e}")
        return []


async def main():
    """
    Main execution function:
    1. Loads tools from the MCP server.
    2. Creates a LangChain agent with those tools.
    3. Enters a chat loop for a continuous, context-aware conversation.
    """
    # --- Step 1: Get Tools from MCP Server ---
    print("--- Loading Tools from MCP Server ---")
    mcp_tools = await get_mcp_tools()

    if not mcp_tools:
        print("\nHalting execution because no tools could be loaded.")
        return

    # --- Step 2: Set up the Agent ---
    print("\n--- Creating Agent with a Google Gemini LLM ---")
    
    # ** CHANGED: Check for Google API Key **
    if "GOOGLE_API_KEY" not in os.environ:
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google AI API Key: ")

    # ** CHANGED: Instantiate the Google Gemini model **
    # Using a fast and capable model like flash is good for chat.
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
    
    # create_react_agent from langgraph works with any compliant chat model.
    agent_executor = create_react_agent(llm, mcp_tools)

    print("✅ Agent created successfully! You can now start chatting.")
    print("   Type 'exit' or 'quit' to end the conversation.")

    # --- Step 3: Start the Chat Loop ---
    conversation_history: List[BaseMessage] = []

    while True:
        try:
            user_query = input("\nYou: ")
            if not user_query or user_query.lower() in ["exit", "quit"]:
                print("Session ended. Goodbye!")
                break

            print("Agent is thinking...")

            result = await agent_executor.ainvoke(
                {"messages": conversation_history + [HumanMessage(content=user_query)]}
            )
            
            conversation_history = result["messages"]
            final_answer = conversation_history[-1].content
            print(f"\nAgent: {final_answer}")

        except KeyboardInterrupt:
            print("\nConversation interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            break


if __name__ == "__main__":
    asyncio.run(main())

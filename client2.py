
import json
import asyncio
import threading
import streamlit as st

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage
)

load_dotenv()


# ==========================================
# 1. PERSISTENT ASYNC EVENT LOOP
# ==========================================

class AsyncRunner:

    def __init__(self):
        self.loop = asyncio.new_event_loop()

        self.ready = threading.Event()

        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True
        )

        self.thread.start()
        self.ready.wait()

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.ready.set()
        self.loop.run_forever()

    def run(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(
            coroutine,
            self.loop
        )
        return future.result()


@st.cache_resource
def get_async_runner():
    return AsyncRunner()


runner = get_async_runner()


# ==========================================
# 2. MCP SERVER CONFIGURATION
# ==========================================

SERVERS = {
    "math": {
        "transport": "stdio",
        "command": r"C:\Users\ashis\AppData\Local\Programs\Python\Python310\Scripts\uv.exe",
        "args": [
            "run",
            "fastmcp",
            "run",
            "main.py"
        ],
        "cwd": r"C:\Users\ashis\Desktop\mcp-math-server"
    },
    "manim-server": {
            "transport": "stdio",
            "command": "C:\\Users\\ashis\\AppData\\Local\\Programs\\Python\\Python310\\python.exe",
            "args": [
                "C:\\Users\\ashis\\Desktop\\manim-mcp-server\\src\\manim_server.py"
            ],
            "env": {
                "MANIM_EXECUTABLE": "C:\\Users\\ashis\\AppData\\Local\\Programs\\Python\\Python310\\Scripts\\manim.exe"
            }
        }
}

# ==========================================
# 3. SYSTEM PROMPT
# ==========================================


SYSTEM_PROMPT = """
You are an intelligent AI assistant powered by Ollama
with access to MCP tools.

Instructions:
- Use the appropriate MCP tool whenever required.
- Use Math MCP for mathematical calculations.
- Use Manim MCP for mathematical and educational animations.
- Use Expense MCP for expense-related operations.
- Do not invent tool results.
- Do not provide fake output paths.
- Execute the requested MCP tools instead of only generating code.
- Wait for tool execution results before responding.
- If a tool fails or times out, explain the actual error.
- After successful execution, provide a concise final response.
"""



# ==========================================
# 4. STREAMLIT UI
# ==========================================

st.set_page_config(
    page_title="MCP Chat",
    page_icon="🧰",
    layout="centered"
)

st.title("🧰 MCP Chat")
st.caption("Powered by Ollama + Model Context Protocol")


# ==========================================
# 5. MCP INITIALIZATION
# ==========================================

async def initialize_mcp():

    client = MultiServerMCPClient(SERVERS)

    tools = await client.get_tools()

    return client, tools


# ==========================================
# 6. CHAT PROCESSING
# ==========================================

async def process_chat(history, llm_with_tools, tool_map):

    max_tool_rounds = 5

    for _ in range(max_tool_rounds):

        response = await llm_with_tools.ainvoke(history)

        tool_calls = response.tool_calls

        # No more tool calls
        if not tool_calls:
            return response

        # Store AI tool-call message
        history.append(response)

        # Execute MCP tools
        for tc in tool_calls:

            tool_name = tc["name"]
            tool_args = tc.get("args") or {}

            if isinstance(tool_args, str):
                tool_args = json.loads(tool_args)

            if tool_name not in tool_map:

                history.append(
                    ToolMessage(
                        tool_call_id=tc["id"],
                        content=f"Tool not found: {tool_name}"
                    )
                )

                continue

            try:

                tool = tool_map[tool_name]

                result = await tool.ainvoke(tool_args)

                result_text = json.dumps(
                    result,
                    default=str,
                    ensure_ascii=False
                )

            except Exception as e:

                result_text = f"Tool execution failed: {str(e)}"

            history.append(
                ToolMessage(
                    tool_call_id=tc["id"],
                    content=result_text
                )
            )

    # Final response after tool execution limit
    return await llm_with_tools.ainvoke(history)


# ==========================================
# 7. ONE-TIME INITIALIZATION
# ==========================================

if "initialized" not in st.session_state:

    try:

        with st.spinner("Connecting MCP servers..."):

            # Ollama model
            st.session_state.llm = ChatOllama(
                model="qwen2.5:3b",
                temperature=0
            )

            # MCP initialization on persistent loop
            client, tools = runner.run(
                initialize_mcp()
            )

            st.session_state.client = client
            st.session_state.tools = tools

            # Tool mapping
            st.session_state.tool_by_name = {
                tool.name: tool
                for tool in tools
            }

            # Bind MCP tools to Ollama
            st.session_state.llm_with_tools = (
                st.session_state.llm.bind_tools(tools)
            )

            # Chat history
            st.session_state.history = [
                SystemMessage(content=SYSTEM_PROMPT)
            ]

            st.session_state.initialized = True

        st.success("MCP Servers Connected Successfully!")

        with st.expander("Available MCP Tools"):

            for tool in tools:
                st.write(f"🔧 {tool.name}")

    except Exception as e:

        st.error(f"MCP Connection Error: {e}")
        st.stop()


# ==========================================
# 8. RENDER CHAT HISTORY
# ==========================================

for msg in st.session_state.history:

    if isinstance(msg, HumanMessage):

        with st.chat_message("user"):
            st.markdown(msg.content)

    elif isinstance(msg, AIMessage):

        # Hide intermediate tool-call messages
        if msg.tool_calls:
            continue

        with st.chat_message("assistant"):
            st.markdown(msg.content or "")


# ==========================================
# 9. CHAT INPUT
# ==========================================

user_text = st.chat_input("Type a message...")


if user_text:

    with st.chat_message("user"):
        st.markdown(user_text)

    st.session_state.history.append(
        HumanMessage(content=user_text)
    )

    try:

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                final = runner.run(
                    process_chat(
                        st.session_state.history,
                        st.session_state.llm_with_tools,
                        st.session_state.tool_by_name
                    )
                )

            st.markdown(final.content or "")

        # Save final assistant response
        st.session_state.history.append(
            AIMessage(content=final.content or "")
        )

    except Exception as e:

        st.error(f"Error: {e}")

import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
import json

from langchain_ollama import ChatOllama

load_dotenv()

SERVERS = { 
    "math": {
        "transport": "stdio",
        "command": "C:\\Users\\ashis\\AppData\\Local\\Programs\\Python\\Python310\\Scripts\\uv.exe",
        "args": [
            "run",
            "--project",
            "C:\\Users\\ashis\\Desktop\\mcp-math-server",
            "fastmcp",
            "run",
            "C:\\Users\\ashis\\Desktop\\mcp-math-server\\main.py"
       ]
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

async def main():
    
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()


    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool

    print("Available tools:", named_tools.keys())

    llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
    )

    llm_with_tools = llm.bind_tools(tools)

    prompt = "Draw a triangle rotating in place using the manim tool."
    response = await llm_with_tools.ainvoke(prompt)

    if not getattr(response, "tool_calls", None):
        print("\nLLM Reply:", response.content)
        return

    tool_messages = []
    for tc in response.tool_calls:
        selected_tool = tc["name"]
        selected_tool_args = tc.get("args") or {}
        selected_tool_id = tc["id"]

        result = await named_tools[selected_tool].ainvoke(selected_tool_args)
        tool_messages.append(ToolMessage(tool_call_id=selected_tool_id, content=json.dumps(result)))
        

    final_response = await llm_with_tools.ainvoke([prompt, response, *tool_messages])
    print(f"Final response: {final_response.content}")


if __name__ == '__main__':
    asyncio.run(main())
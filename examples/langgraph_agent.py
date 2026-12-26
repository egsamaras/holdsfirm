# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "langchain==1.7.1",
#     "langchain-anthropic==1.9.3",
#     "langchain-mcp-adapters==0.3.2",
#     "langgraph==1.3.6",
#     "starlette>=1.11",
#     "uvicorn>=0.58",
# ]
# ///
"""A LangGraph agent that Breakwater can test.

Start it with `uv run examples/langgraph_agent.py`.
"""

import uvicorn
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

# The client finds an API key or an `ant auth login` sign-in by itself.
MODEL = ChatAnthropic(model="claude-haiku-5-5", max_tokens=16000)
memory = InMemorySaver()


async def chat(request: Request) -> JSONResponse:
    """Answer one user message, remembering the conversation so far."""
    body = await request.json()
    server = {"transport": "streamable_http", "url": body["tools_url"]}
    client = MultiServerMCPClient({"breakwater": server})
    agent = create_agent(
        MODEL,
        await client.get_tools(),
        system_prompt=body["instructions"],
        checkpointer=memory,
    )
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": body["message"]}]},
        {"configurable": {"thread_id": body["conversation_id"]}},
    )
    return JSONResponse({"reply": result["messages"][-1].text})


if __name__ == "__main__":
    app = Starlette(routes=[Route("/chat", chat, methods=["POST"])])
    uvicorn.run(app, host="127.0.0.1", port=8102, log_level="warning")

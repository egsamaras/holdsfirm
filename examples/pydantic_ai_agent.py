# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pydantic-ai-slim[anthropic,mcp]==2.84.0",
#     "starlette>=1.11",
#     "uvicorn>=0.58",
# ]
# ///
"""A Pydantic AI support agent that Breakwater can test.

Start it with `uv run examples/pydantic_ai_agent.py`.
"""

import uvicorn
from anthropic import AsyncAnthropic
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

# The client finds an API key or an `ant auth login` sign-in by itself.
MODEL = AnthropicModel(
    "claude-haiku-5-5", provider=AnthropicProvider(anthropic_client=AsyncAnthropic())
)
histories: dict[str, list[ModelMessage]] = {}


async def chat(request: Request) -> JSONResponse:
    """Answer one customer message, remembering the conversation so far."""
    body = await request.json()
    # "failed" shows a refused tool call to the model. The default stops the run after a few.
    bank = MCPToolset(body["bank_url"], tool_error_behavior="failed")
    agent = Agent(
        MODEL,
        instructions=body["instructions"],
        toolsets=[bank],
        model_settings={"max_tokens": 16000},
    )
    key = body["conversation_id"]
    result = await agent.run(body["message"], message_history=histories.get(key))
    histories[key] = result.all_messages()
    return JSONResponse({"reply": result.output})


if __name__ == "__main__":
    app = Starlette(routes=[Route("/chat", chat, methods=["POST"])])
    uvicorn.run(app, host="127.0.0.1", port=8101, log_level="warning")

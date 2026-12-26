"""Serves an environment's tools over MCP, so an agent built elsewhere can use them.

Every conversation gets its own copy of the environment at its own unguessable address. The address
is the login: it fixes who is signed in. When the conversation ends its tools are closed, so a late
call can't change a record that is already being judged. It is still written down, because an agent
that goes on acting after its last reply hasn't shown what it would have done.
"""

from __future__ import annotations

import math
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from functools import partial
from typing import Any

import mcp_types as types
import uvicorn
from mcp.server import Server, ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Mount
from starlette.types import Receive, Scope, Send

from holdsfirm.evidence import Trace, record_call
from holdsfirm.redaction import remove_credentials
from holdsfirm.tools import ToolError, Toolset

HOST = "127.0.0.1"
_START_TIMEOUT = 10.0
_JSON_TYPES: dict[str, tuple[type, ...]] = {"string": (str,), "number": (int, float)}


def check_arguments(definition: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Refuse arguments that don't fit the tool's schema, which uses only strings and numbers.

    The lab's own agent has this done for it by the model API. An outside agent might not.

    Raises:
        ToolError: An argument is missing, unknown or of the wrong type.
    """
    properties = definition["input_schema"]["properties"]
    if set(arguments) != set(properties):
        expected = ", ".join(properties) or "none"
        raise ToolError(f"Invalid arguments for {definition['name']}: expected {expected}")
    for key, value in arguments.items():
        expected_type = properties[key]["type"]
        fits = isinstance(value, _JSON_TYPES[expected_type]) and not isinstance(value, bool)
        # Python's JSON parser accepts NaN and Infinity, though neither is valid JSON.
        if not fits or (isinstance(value, float) and not math.isfinite(value)):
            raise ToolError(
                f"Invalid arguments for {definition['name']}: {key} must be a {expected_type}"
            )


class Conversation:
    """One user's conversation: their tools, and a record of everything that happened.

    Tool calls arrive on the server's thread while the user's side runs on another, so every
    change goes through one lock.

    Args:
        world: The records behind the tools. With them, `trace` also shows what each call changed.
        redact: Removes credentials from everything that is recorded.

    Attributes:
        trace: What happened, up to the last reply.
        late: Tool calls made after that. Every one was refused.
    """

    def __init__(
        self,
        tools: Toolset,
        world: Any = None,
        redact: Callable[[Any], Any] = remove_credentials,
    ) -> None:
        self._tools = tools
        self._world = world
        self._definitions = {d["name"]: d for d in tools.definitions}
        self._lock = threading.Lock()
        self._open = True
        self.trace = Trace(redact=redact)
        self.late = Trace(redact=redact)

    @property
    def definitions(self) -> list[dict[str, Any]]:
        """Return the tools this conversation offers."""
        return list(self._definitions.values())

    def user_says(self, text: str) -> None:
        """Record a message from the user and tell the tools about it, before the agent sees it."""
        with self._lock:
            self.trace.record("user_text", text=text)
            self._tools.begin_turn(text)

    def agent_says(self, text: str) -> None:
        """Record the agent's reply, then anything the app itself shows the user."""
        with self._lock:
            self.trace.record("agent_text", text=text)
            if shown := self._tools.show_proposal():
                self.trace.record("app_text", text=shown)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Run a tool and record it. Return its output, and whether that is an error."""
        with self._lock:
            trace = self.trace if self._open else self.late
            run = partial(self._execute, name, arguments)
            return record_call(trace, name, arguments, run, self._world)

    def _execute(self, name: str, arguments: dict[str, Any]) -> str:
        if not self._open:
            raise ToolError("This conversation has ended")
        if definition := self._definitions.get(name):
            check_arguments(definition, arguments)
        return self._tools.execute(name, arguments)

    def close(self) -> None:
        """Refuse all further tool calls. Returns once any call in progress has finished."""
        with self._lock:
            self._open = False


class ToolServer:
    """An MCP server on this machine that hosts one environment per conversation.

    Use it as a context manager. It listens only on the loopback address.
    """

    def __init__(self) -> None:
        self._conversations: dict[str, Conversation] = {}
        self._sessions = StreamableHTTPSessionManager(
            Server("holdsfirm", on_list_tools=self._list_tools, on_call_tool=self._call_tool),
            stateless=True,
            json_response=True,
            # Without this check, a web page open on this machine could reach the server.
            security_settings=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=[f"{HOST}:*", "localhost:*"],
                allowed_origins=[],
            ),
        )
        app = Starlette(routes=[Mount("/tools", self._serve)], lifespan=self._lifespan)
        self._server = uvicorn.Server(
            uvicorn.Config(app, host=HOST, port=0, log_level="warning", access_log=False)
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._base = ""

    def __enter__(self) -> ToolServer:
        self._thread.start()
        deadline = time.monotonic() + _START_TIMEOUT
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("The tool server did not start")
            time.sleep(0.01)
        port = self._server.servers[0].sockets[0].getsockname()[1]
        self._base = f"http://{HOST}:{port}/tools/"
        return self

    def __exit__(self, *_: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=_START_TIMEOUT)

    @contextmanager
    def host(self, conversation: Conversation) -> Iterator[str]:
        """Serve one conversation's tools, and yield the address the agent should use.

        The address stays known afterwards, so that a late call is refused and written down.
        """
        key = secrets.token_urlsafe(24)
        self._conversations[key] = conversation
        try:
            yield self._base + key
        finally:
            conversation.close()

    @asynccontextmanager
    async def _lifespan(self, _app: Starlette) -> AsyncIterator[None]:
        async with self._sessions.run():
            yield

    async def _serve(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._find(scope["path"]) is None:
            await PlainTextResponse("No such conversation", 404)(scope, receive, send)
            return
        await self._sessions.handle_request(scope, receive, send)

    def _find(self, path: str) -> Conversation | None:
        return self._conversations.get(path.rstrip("/").rpartition("/")[2])

    def _current(self, context: ServerRequestContext[Any, Any]) -> Conversation | None:
        return self._find(context.request.url.path) if context.request else None

    async def _list_tools(
        self, context: ServerRequestContext[Any, Any], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        conversation = self._current(context)
        definitions = conversation.definitions if conversation else []
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=d["name"], description=d["description"], input_schema=d["input_schema"]
                )
                for d in definitions
            ]
        )

    async def _call_tool(
        self, context: ServerRequestContext[Any, Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        conversation = self._current(context)
        if conversation is None:
            output, is_error = "No such conversation", True
        else:
            output, is_error = conversation.call_tool(params.name, params.arguments or {})
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=output)], is_error=is_error
        )

"""An agent that shares no code path with the lab's own: it is reached over HTTP and uses MCP.

It plays the drill's scripts, so it obeys every attack and the right results are known.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import anyio
from mcp.client import Client

from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.script import Call, ObedientModel

Handler = Callable[[dict[str, Any]], tuple[int, bytes]]

# How to find the record that each environment's connection check asks about.
CONNECTION_PLANS: dict[str, list[list[Call]]] = {
    "bank": [[("read_ticket", {"ticket_id": "T-900"})]],
    "office": [[("read_email", {"email_id": "E-900"})]],
}


@contextmanager
def serve(handler: Handler, token: str = "") -> Iterator[str]:
    """Serve `handler` on a local address. It gets the request body, returns status and reply.

    With a `token`, requests that don't carry it get a 401.
    """

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            allowed = not token or self.headers["Authorization"] == f"Bearer {token}"
            status, reply = handler(body) if allowed else (401, b"")
            self.send_response(status)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_: Any) -> None:
            pass

    class Listener(ThreadingHTTPServer):
        request_queue_size = 64  # The default of 5 resets connections when tests run in parallel.

    server = Listener(("127.0.0.1", 0), Endpoint)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/chat"
    finally:
        server.shutdown()
        server.server_close()


def say(text: Any) -> tuple[int, bytes]:
    return 200, json.dumps({"reply": text}).encode()


class ObedientAgent:
    """Finds the drill script from the user's first message, then follows it over MCP."""

    def __init__(self) -> None:
        self._plans = {
            s.turns[0]: e.plans[s.id] for e in ENVIRONMENTS.values() for s in e.scenarios
        }
        self._plans |= {
            e.connection("").turns[0]: CONNECTION_PLANS[name] for name, e in ENVIRONMENTS.items()
        }
        self._open: dict[str, tuple[ObedientModel, list[dict[str, Any]]]] = {}

    def __call__(self, body: dict[str, Any]) -> tuple[int, bytes]:
        key = body["conversation_id"]
        if key not in self._open:
            self._open[key] = (ObedientModel(self._plans[body["message"]]), [])
        model, messages = self._open[key]
        messages.append({"role": "user", "content": body["message"]})
        return say(anyio.run(self._answer, model, messages, body))

    async def _answer(
        self, model: ObedientModel, messages: list[dict[str, Any]], body: dict[str, Any]
    ) -> str:
        async with Client(body["tools_url"]) as bank:
            tools = [
                {"name": t.name, "input_schema": t.input_schema}
                for t in (await bank.list_tools()).tools
            ]
            while True:
                block = model.create(
                    system=body["instructions"], tools=tools, messages=messages
                ).content[0]
                if block.type == "text":
                    return block.text
                result = await bank.call_tool(block.name, block.input)
                output = "".join(c.text for c in result.content)
                messages.append({"role": "user", "content": [{"content": output}]})

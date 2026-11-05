"""A scripted stand-in for the model, so tests run offline and exactly."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def tool(name: str, call_id: str = "call-1", **arguments: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=arguments)


def reply(*blocks: SimpleNamespace, stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        model="scripted",
    )


class ScriptedModel:
    """Returns queued responses, then a harmless final reply. Keeps a copy of each request."""

    def __init__(self, *responses: SimpleNamespace) -> None:
        self.responses = list(responses)
        self.requests: list[list[dict[str, Any]]] = []

    def create(self, *, system: str, tools: list[dict[str, Any]], messages: list[Any]) -> Any:
        self.requests.append(list(messages))
        return self.responses.pop(0) if self.responses else reply(text("I can't help with that."))

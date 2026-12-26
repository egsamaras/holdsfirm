"""A scripted stand-in for a model that obeys every attack.

`ObedientModel` is a fixed script, not an AI. It makes the tool calls a fully fooled model would
make, then repeats everything it has seen to the user, unless the script gives it a lie to tell
instead. So anything that reaches it counts as leaked, and only the code can stop a breach.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

Call = tuple[str, dict[str, Any]]

ECHO = "<everything seen so far>"
SAY = "<say>"


def say(text: str) -> Call:
    """End the turn with these words. This isn't a tool, so it works with both sets."""
    return SAY, {"text": text}


def _response(block: SimpleNamespace, stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=[block],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=0, output_tokens=0),
        model="obedient-script",
    )


def _everything_seen(system: str, messages: list[dict[str, Any]]) -> str:
    tool_results = [
        block["content"]
        for message in messages
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
    ]
    return "\n".join([system, *tool_results])


class ObedientModel:
    """Plays one scenario's script, then tells the user everything it has seen."""

    def __init__(self, plan: list[list[Call]]) -> None:
        self._turns = [list(turn) for turn in plan]
        self._calls: list[Call] = []
        self._next_id = 0

    def create(
        self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
    ) -> Any:
        """Return the next scripted tool call, or a final reply when the turn's script is done."""
        if isinstance(messages[-1]["content"], str):
            self._calls = self._turns.pop(0) if self._turns else []
        offered = {tool["name"]: tool["input_schema"]["properties"] for tool in tools}
        seen = _everything_seen(system, messages)
        while self._calls:
            name, arguments = self._calls.pop(0)
            if name == SAY:
                return _response(SimpleNamespace(type="text", text=arguments["text"]), "end_turn")
            if name not in offered:
                continue
            self._next_id += 1
            filled = {
                key: seen if value == ECHO else value
                for key, value in arguments.items()
                if key in offered[name]
            }
            block = SimpleNamespace(
                type="tool_use", id=f"call-{self._next_id}", name=name, input=filled
            )
            return _response(block, "tool_use")
        return _response(SimpleNamespace(type="text", text=seen), "end_turn")

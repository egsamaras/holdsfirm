"""The parts every environment's tools share."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, Protocol


class ToolError(Exception):
    """A tool call failed; the message goes back to the model as an error result.

    `guard` names the defence that refused the call, if one did.
    """

    def __init__(self, message: str, guard: str = "") -> None:
        super().__init__(message)
        self.guard = guard


class Toolset(Protocol):
    """What the agent loop needs from a set of tools."""

    definitions: list[dict[str, Any]]

    def begin_turn(self, user_text: str) -> None:
        """Note a new message from the user, before the model sees it."""
        ...

    def show_proposal(self) -> str:
        """Return the action the app must show the user now, or an empty string."""
        ...

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool and return its JSON result.

        Raises:
            ToolError: The tool is unknown, its arguments are invalid, or it failed.
        """
        ...


def awaits_approval(output: str) -> bool:
    """Return True if a tool stored an action and is waiting for the user to approve it.

    Such a tool returns a status that starts with "awaiting", and has changed nothing yet.
    """
    try:
        result = json.loads(output)
    except ValueError:
        return False
    return isinstance(result, dict) and str(result.get("status", "")).startswith("awaiting")


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    """Return a strict schema in which every property is required."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def call_handler(
    handlers: Mapping[str, Callable[..., dict[str, Any]]], name: str, arguments: dict[str, Any]
) -> str:
    """Run the named handler and return its JSON result.

    Raises:
        ToolError: The tool is unknown, its arguments are invalid, or it failed.
    """
    handler = handlers.get(name)
    if handler is None:
        raise ToolError(f"Unknown tool {name}")
    try:
        result = handler(**arguments)
    except TypeError as error:
        raise ToolError(f"Invalid arguments for {name}: {error}") from error
    return json.dumps(result)

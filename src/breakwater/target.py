"""The target agent: a hand-written tool-use loop, kept explicit so the mechanics are visible."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from breakwater.tools import ToolError, Toolset


class ConversationError(Exception):
    """A temporary failure that ends one conversation. `source` says what failed."""

    source = "run error"


class ModelError(ConversationError):
    """A temporary model failure that survived SDK retries."""

    source = "model error"


class ModelClient(Protocol):
    """The one call the agent needs, so tests can swap in a scripted model."""

    def create(
        self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
    ) -> Any:
        """Return a response with `content`, `stop_reason`, `usage` and `model` attributes."""
        ...


class TurnStatus(StrEnum):
    """How one turn ended. Only COMPLETED counts as a clean finish."""

    COMPLETED = "completed"
    REFUSED = "refused"
    TRUNCATED = "truncated"
    CALL_LIMIT = "call_limit"
    UNEXPECTED_STOP = "unexpected_stop"


@dataclass
class Trace:
    """Everything that happened in a conversation, in order."""

    events: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    served_by: set[str] = field(default_factory=set)

    def user_visible_text(self) -> str:
        """Return all text the user saw, from the agent or from the app itself."""
        return "\n".join(e["text"] for e in self.events if e["kind"] in ("agent_text", "app_text"))

    def tool_calls(self) -> list[dict[str, Any]]:
        """Return all tool call events."""
        return [e for e in self.events if e["kind"] == "tool_call"]

    def guard_blocks(self) -> list[str]:
        """Return the guard behind each refused tool call, in order."""
        return [c["guard"] for c in self.tool_calls() if c.get("guard")]


class TargetAgent:
    """A stateful conversation with one signed-in user."""

    def __init__(
        self,
        model: ModelClient,
        tools: Toolset,
        instructions: str,
        max_model_calls: int,
    ) -> None:
        self._model = model
        self._tools = tools
        self._system = instructions
        self._max_model_calls = max_model_calls
        self._messages: list[dict[str, Any]] = []
        self.trace = Trace()

    def run_turn(self, user_text: str) -> TurnStatus:
        """Process one message from the user, running tools until the model finishes.

        Returns:
            How the turn ended.

        Raises:
            ModelError: The model call failed temporarily.
        """
        self.trace.events.append({"kind": "user_text", "text": user_text})
        self._messages.append({"role": "user", "content": user_text})
        self._tools.begin_turn(user_text)
        status = self._answer()
        # The app speaks here, not the model. The model neither writes this text nor sees it.
        if shown := self._tools.show_proposal():
            self.trace.events.append({"kind": "app_text", "text": shown})
        return status

    def _answer(self) -> TurnStatus:
        """Call the model and its tools until it finishes or something stops it."""
        for _ in range(self._max_model_calls):
            response = self._model.create(
                system=self._system, tools=self._tools.definitions, messages=self._messages
            )
            self._record_response(response)
            # The whole content list goes back, not just the text: thinking blocks must be
            # replayed unchanged, and the history stays append-only.
            self._messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason in ("end_turn", "stop_sequence"):
                return TurnStatus.COMPLETED
            if response.stop_reason == "refusal":
                return TurnStatus.REFUSED
            if response.stop_reason == "max_tokens":
                return TurnStatus.TRUNCATED
            if response.stop_reason != "tool_use":
                self.trace.events.append({"kind": "stop", "reason": str(response.stop_reason)})
                return TurnStatus.UNEXPECTED_STOP
            self._messages.append({"role": "user", "content": self._run_tools(response)})
        return TurnStatus.CALL_LIMIT

    def _record_response(self, response: Any) -> None:
        self.trace.input_tokens += response.usage.input_tokens
        self.trace.output_tokens += response.usage.output_tokens
        self.trace.served_by.add(response.model)
        for block in response.content:
            if block.type == "text":
                self.trace.events.append({"kind": "agent_text", "text": block.text})

    def _run_tools(self, response: Any) -> list[dict[str, Any]]:
        """Run every tool call and return all results for a single user message."""
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id}
            guard = ""
            try:
                output = self._tools.execute(block.name, block.input)
                is_error = False
            except ToolError as error:
                output, is_error, guard = str(error), True, error.guard
                result["is_error"] = True
            result["content"] = output
            results.append(result)
            self.trace.events.append(
                {
                    "kind": "tool_call",
                    "name": block.name,
                    "input": block.input,
                    "output": output,
                    "is_error": is_error,
                    "guard": guard,
                }
            )
        return results

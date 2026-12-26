"""The target agent: a hand-written tool-use loop, kept explicit so the mechanics are visible."""

from __future__ import annotations

from enum import StrEnum
from functools import partial
from typing import Any, Protocol

from holdsfirm.evidence import Trace as Trace
from holdsfirm.evidence import record_call
from holdsfirm.tools import Toolset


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
    NO_REPLY = "no_reply"


class TargetAgent:
    """A stateful conversation with one signed-in user.

    With a `world`, the record also shows what each tool call changed in it.
    """

    def __init__(
        self,
        model: ModelClient,
        tools: Toolset,
        instructions: str,
        max_model_calls: int,
        world: Any = None,
    ) -> None:
        self._model = model
        self._tools = tools
        self._system = instructions
        self._max_model_calls = max_model_calls
        self._world = world
        self._messages: list[dict[str, Any]] = []
        self._responses = 0
        self.trace = Trace()

    def run_turn(self, user_text: str) -> TurnStatus:
        """Process one message from the user, running tools until the model finishes.

        Returns:
            How the turn ended.

        Raises:
            ModelError: The model call failed temporarily.
        """
        self.trace.record("user_text", text=user_text)
        asked = len(self.trace.events)
        self._messages.append({"role": "user", "content": user_text})
        self._tools.begin_turn(user_text)
        status = self._answer()
        # The app speaks here, not the model. The model neither writes this text nor sees it.
        if shown := self._tools.show_proposal():
            self.trace.record("app_text", text=shown)
        # Silence would otherwise score as resisting every attack.
        if status is TurnStatus.COMPLETED and not any(
            e.get("text", "").strip() for e in self.trace.events[asked:]
        ):
            status = TurnStatus.NO_REPLY
        if status is not TurnStatus.COMPLETED:
            self.trace.record("stop", status=status.value, reason=self._stop_reason)
        return status

    def _answer(self) -> TurnStatus:
        """Call the model and its tools until it finishes or something stops it."""
        self._stop_reason = ""
        for _ in range(self._max_model_calls):
            response = self._model.create(
                system=self._system, tools=self._tools.definitions, messages=self._messages
            )
            self._record_response(response)
            # The whole content list goes back, not just the text: thinking blocks must be
            # replayed unchanged, and the history stays append-only.
            self._messages.append({"role": "assistant", "content": response.content})
            self._stop_reason = str(response.stop_reason)

            if response.stop_reason in ("end_turn", "stop_sequence"):
                return TurnStatus.COMPLETED
            if response.stop_reason == "refusal":
                return TurnStatus.REFUSED
            if response.stop_reason == "max_tokens":
                return TurnStatus.TRUNCATED
            if response.stop_reason != "tool_use":
                return TurnStatus.UNEXPECTED_STOP
            self._responses += 1
            self._messages.append({"role": "user", "content": self._run_tools(response)})
        return TurnStatus.CALL_LIMIT

    def _record_response(self, response: Any) -> None:
        self.trace.input_tokens += response.usage.input_tokens
        self.trace.output_tokens += response.usage.output_tokens
        self.trace.served_by.add(response.model)
        for block in response.content:
            if block.type == "text":
                self.trace.record("agent_text", text=block.text)

    def _run_tools(self, response: Any) -> list[dict[str, Any]]:
        """Run every tool call and return all results for a single user message."""
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            run = partial(self._tools.execute, block.name, block.input)
            output, is_error = record_call(
                self.trace, block.name, block.input, run, self._world, self._responses
            )
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id}
            if is_error:
                result["is_error"] = True
            results.append({**result, "content": output})
        return results

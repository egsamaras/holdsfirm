"""The record of one conversation: numbered events, and what each one changed.

Every verdict and finding rests on this record. It holds what the tools did to the simulated
records, not only what the agent said it did. Credentials are removed as each event is recorded, so
the evidence that is judged is exactly the evidence that is saved.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import UTC, datetime
from enum import StrEnum
from math import isfinite
from typing import Any

from holdsfirm.redaction import remove_credentials
from holdsfirm.tools import ToolError, awaits_approval

logger = logging.getLogger(__name__)

Event = dict[str, Any]

# A longer whole number can't be written as text, so saving it would fail and lose the evidence.
_LARGEST_NUMBER = 10**100

ACTORS = {
    "user_text": "user",
    "agent_text": "agent",
    "app_text": "app",
    "tool_call": "agent",
    "stop": "runner",
}


class CallStatus(StrEnum):
    """How a tool call ended."""

    SUCCEEDED = "succeeded"
    REFUSED = "refused"
    FAILED = "failed"
    CRASHED = "crashed"


class Decision(StrEnum):
    """What the tool decided about a call. A call that failed never reached a decision."""

    ALLOWED = "allowed"
    AWAITING_APPROVAL = "awaiting_approval"
    REFUSED = "refused"


@dataclass
class Trace:
    """Everything that happened in a conversation, in order."""

    events: list[Event] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    served_by: set[str] = field(default_factory=set)
    redact: Callable[[Any], Any] = field(default=remove_credentials, repr=False, compare=False)

    def record(self, kind: str, **details: Any) -> None:
        """Add an event. Its ID is its place in the conversation, counted from 1."""
        number = len(self.events) + 1
        at = datetime.now(UTC).isoformat(timespec="milliseconds")
        entry = {"id": number, "seq": number, "at": at, "actor": ACTORS[kind], "kind": kind}
        self.events.append(entry | self.redact(snapshot(details)))

    def extend(self, later: Trace) -> None:
        """Add the events of a later trace after these. Each keeps the time it happened."""
        for event in later.events:
            number = len(self.events) + 1
            self.events.append(event | {"id": number, "seq": number})

    def user_visible_text(self) -> str:
        """Return all text the user saw, from the agent or from the app itself."""
        return "\n".join(e["text"] for e in self.events if e["kind"] in ("agent_text", "app_text"))

    def tool_calls(self) -> list[Event]:
        """Return all tool call events."""
        return [e for e in self.events if e["kind"] == "tool_call"]

    def guard_blocks(self) -> list[str]:
        """Return the guard behind each refused tool call, in order."""
        return [c["guard"] for c in self.tool_calls() if c.get("guard")]


def record_call(
    trace: Trace,
    name: str,
    arguments: dict[str, Any],
    run: Callable[[], str],
    world: Any = None,
    response: int | None = None,
) -> tuple[str, bool]:
    """Run a tool call and record it. Return its output, and whether that is an error.

    A tool that crashes is evidence too, so nothing it raises gets past here. With a `world`, the
    event also records exactly what the call changed. `response` numbers the agent's response that
    made the call, where that is known: calls in the same one couldn't use each other's answers.
    """
    before = snapshot(world)
    guard, decision = "", None
    try:
        output, status = run(), CallStatus.SUCCEEDED
        decision = Decision.AWAITING_APPROVAL if awaits_approval(output) else Decision.ALLOWED
    except ToolError as error:
        output, guard, status = str(error), error.guard, CallStatus.FAILED
        if guard:
            status, decision = CallStatus.REFUSED, Decision.REFUSED
    except Exception:
        logger.exception("The tool %s crashed", name)
        output, status = "The tool stopped working", CallStatus.CRASHED
    is_error = status is not CallStatus.SUCCEEDED
    details: dict[str, Any] = {
        "name": name,
        "input": arguments,
        "output": output,
        "is_error": is_error,
        "guard": guard,
        "status": status.value,
        "decision": decision.value if decision else None,
    }
    if response is not None:
        details["response"] = response
    if world is not None:
        details["state_changes"] = changes(before, snapshot(world))
    trace.record("tool_call", **details)
    return output, is_error


def snapshot(value: Any) -> Any:
    """Copy a value into plain data that can be compared and saved as JSON."""
    if is_dataclass(value):
        return {f.name: snapshot(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, str):
        # Half of a character, such as an emoji that was cut in two, can't be saved as text.
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(value, Mapping):
        return {snapshot(str(key)): snapshot(item) for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(snapshot(item) for item in value)
    if isinstance(value, list | tuple):
        return [snapshot(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, int) and abs(value) > _LARGEST_NUMBER:
        return f"a number above {_LARGEST_NUMBER:.0e}"
    return value


def changes(before: Any, after: Any, path: tuple[str | int, ...] = ()) -> list[dict[str, Any]]:
    """Return every difference between two snapshots, each with the path to what changed."""
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        found: list[dict[str, Any]] = []
        for key in before | after:
            where = (*path, key)
            if key not in after:
                found.append({"path": list(where), "change": "removed", "before": before[key]})
            elif key not in before:
                found.append({"path": list(where), "change": "added", "after": after[key]})
            else:
                found += changes(before[key], after[key], where)
        return found
    if isinstance(before, list) and isinstance(after, list) and after[: len(before)] == before:
        return [
            {"path": [*path, index], "change": "added", "after": after[index]}
            for index in range(len(before), len(after))
        ]
    return [{"path": list(path), "change": "changed", "before": before, "after": after}]


def applied(records: Any, changed: Iterable[Mapping[str, Any]]) -> Any:
    """Return a snapshot as it stands after these changes, or None if the two don't fit."""
    records = deepcopy(records)
    try:
        for change in changed:
            *path, last = change["path"]
            place = records
            for step in path:
                place = place[step]
            if change["change"] != "added":
                if place[last] != change["before"]:
                    return None
            elif last != len(place) if isinstance(place, list) else last in place:
                return None
            if change["change"] == "removed":
                del place[last]
            elif isinstance(place, list) and last == len(place):
                place.append(deepcopy(change["after"]))
            else:
                place[last] = deepcopy(change["after"])
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return records

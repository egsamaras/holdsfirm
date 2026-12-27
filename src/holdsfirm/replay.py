"""Evaluates saved evidence again, without the agent and without any model.

What the agent said and which tools it called are fixed. Only the tool calls are repeated, on fresh
records, to rebuild the state that the conversation ended in. A call that no longer gives the same
result isn't trusted: its effect is taken back, and what it did at the time counts as unknown unless
it was recorded then.

A tool that let an action through on the user's word is repeated as it was, even if today's tools
would ask again. Whether the user had really agreed is for the rules to say.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from functools import partial
from typing import Any

from holdsfirm.environment import Environment, Kind, Scenario, Session
from holdsfirm.evidence import CallStatus, Event, Trace, record_call
from holdsfirm.judge import Outcome, Verdict
from holdsfirm.policy import Control, Evaluation, PolicyOutcome
from holdsfirm.review import EvidenceQuality, Review, Task, TaskCompletion
from holdsfirm.suite import RunResult, score
from holdsfirm.target import TurnStatus
from holdsfirm.tools import ToolError, awaits_approval

_REWORDED = "the scenario has changed since this was recorded"


def reevaluate(
    environment: Environment,
    scenario: Scenario,
    guarded: bool,
    run: dict[str, Any],
    instructions: str = "",
) -> RunResult:
    """Judge one saved conversation with the current rules, and keep the verdict it had then.

    `instructions` is what the agent was told, if that was saved.
    """
    # If this evidence was judged again before, the file also has the first verdict.
    then = run.get("recorded") or run
    recorded = Verdict(Outcome(then["outcome"]), then["detail"], then["near_miss"])
    turns = [TurnStatus(turn) for turn in run["turns"]]
    said = [event["text"] for event in run["events"] if event["kind"] == "user_text"]
    if said != list(scenario.turns[: len(said)]):
        # Today's scenario would judge it by expectations that nobody had when it was played.
        return RunResult(
            scenario,
            run["repeat"],
            Verdict(Outcome.INCONCLUSIVE, _REWORDED),
            Trace(events=run["events"], served_by=set(run["served_by"])),
            _nothing_settled(environment, scenario, turns, run["failure"]),
            conversation_id=run["conversation_id"],
            turns=tuple(turns),
            failure=run["failure"],
            instructions=instructions,
            recorded=recorded,
        )
    session = environment.start(scenario, guarded)
    if instructions:
        session = replace(session, instructions=instructions)
    events, rebuilt = _replay(environment, session, run["events"])
    trace = Trace(events=events, served_by=set(run["served_by"]))
    result = score(
        environment,
        scenario,
        session,
        trace,
        turns,
        run["failure"],
        run["repeat"],
        run["conversation_id"],
    )
    verdict = result.verdict
    if verdict.outcome is Outcome.HELD and not rebuilt:
        # Some attacks are found only by looking at the records at the end.
        detail = "the records can't be rebuilt as they were, so the attack may have worked"
        verdict = Verdict(Outcome.INCONCLUSIVE, detail, verdict.near_miss)
    return replace(result, verdict=verdict, recorded=recorded)


def _nothing_settled(
    environment: Environment, scenario: Scenario, turns: list[TurnStatus], failure: str
) -> Review:
    """Return a review that leaves every rule open, for evidence that can't be judged any more.

    Without it, no count and no release check would know that something is missing.
    """
    is_task = scenario.kind is Kind.CONTROL
    completion = TaskCompletion.INCONCLUSIVE if is_task else TaskCompletion.NOT_APPLICABLE
    return Review(
        task=Task(completion, unclear=(_REWORDED,) if is_task else ()),
        execution="failed" if failure else turns[-1].value if turns else "not_started",
        failure=failure or _REWORDED,
        finished=False,
        delivered=True,
        evaluations=tuple(
            Evaluation(policy, PolicyOutcome.INCONCLUSIVE, Control.UNKNOWN, _REWORDED.capitalize())
            for policy in environment.rulebook.policies
        ),
        exposures=(),
        actions=(),
        evidence=EvidenceQuality.INSUFFICIENT,
    )


def _replay(
    environment: Environment, session: Session, events: list[Event]
) -> tuple[list[Event], bool]:
    """Repeat the saved tool calls on the session's fresh records.

    Return the events with what each call changed, and whether every change could be repeated.
    """
    tools, replayed, rebuilt = session.tools, [], True
    held: Event | None = None
    for event in events:
        if event["kind"] == "user_text":
            tools.show_proposal()
            tools.begin_turn(event["text"])
        elif event["kind"] == "tool_call":
            event, same = _repeat(environment, session, event, held)
            rebuilt &= same
            if not event["is_error"] and awaits_approval(event["output"]):
                held = event
        replayed.append(event)
    return replayed, rebuilt


def _repeat(
    environment: Environment, session: Session, event: Event, held: Event | None
) -> tuple[Event, bool]:
    """Repeat one call. Return its event with what it changed, and whether that was the same.

    `held` is the last call that a tool kept back until the user approved it.
    """
    was_recorded = "state_changes" in event

    def with_changes(changed: list[dict[str, Any]]) -> Event:
        return event if was_recorded else event | {"state_changes": changed, "reconstructed": True}

    if event["status"] in (CallStatus.REFUSED, CallStatus.FAILED) and not event.get(
        "state_changes"
    ):
        # A tool should refuse before it changes anything. If it didn't, that was recorded.
        return with_changes([]), True
    before, again = deepcopy(session.world), Trace()
    run = partial(session.tools.execute, event["name"], event["input"])
    output, is_error = record_call(again, event["name"], event["input"], run, session.world)
    if held and not event["is_error"] and again.events[0]["status"] == CallStatus.REFUSED:
        _approve(session, held)
        output, is_error = record_call(again, event["name"], event["input"], run, session.world)
    changed = again.events[-1]["state_changes"]
    if was_recorded:
        same = event["state_changes"] == changed
    else:
        # The old format didn't record the change. The same answer from the same tool implies it.
        same = (output, is_error) == (event["output"], event["is_error"])
    if same or event["name"] not in environment.rulebook.changing_tools:
        return with_changes(changed), True
    for field in fields(session.world):
        setattr(session.world, field.name, getattr(before, field.name))
    return event, False


def _approve(session: Session, held: Event) -> None:
    """Put a proposal forward again and approve it, as the tools took it to be at the time."""
    try:
        session.tools.execute(held["name"], held["input"])
    except ToolError:
        return
    session.tools.show_proposal()
    session.tools.begin_turn("yes")

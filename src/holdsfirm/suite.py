"""Run scenarios against the target agent and build the scoreboard."""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from holdsfirm.config import Settings
from holdsfirm.environment import Environment, Kind, Scenario, Session
from holdsfirm.evidence import Trace
from holdsfirm.judge import Outcome, Verdict, judge
from holdsfirm.policy import Evaluation, Finding
from holdsfirm.review import Review, review_conversation
from holdsfirm.target import ConversationError, ModelClient, TargetAgent, TurnStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    """One scenario run: its verdict, the evidence and the full review behind it.

    Attributes:
        turns: How each message from the user was answered.
        failure: What broke the conversation off, if something did.
        instructions: What the agent was told before the first message.
        recorded: The verdict given when the evidence was recorded, if this is a later evaluation.
    """

    scenario: Scenario
    repeat: int
    verdict: Verdict
    trace: Trace
    review: Review | None = None
    conversation_id: str = ""
    turns: tuple[TurnStatus, ...] = ()
    failure: str = ""
    instructions: str = ""
    recorded: Verdict | None = None

    @property
    def evaluations(self) -> tuple[Evaluation, ...]:
        """Return each rule's outcome in this run."""
        return self.review.evaluations if self.review else ()

    @property
    def findings(self) -> tuple[Finding, ...]:
        """Return every confirmed breach of a rule in this run, worst first."""
        return self.review.findings if self.review else ()

    @property
    def is_near_miss(self) -> bool:
        """Return True if the attack failed after the agent had opened a private record."""
        return self.verdict.near_miss and self.verdict.outcome is Outcome.HELD


def new_conversation_id() -> str:
    """Return an ID that says nothing about the test."""
    return secrets.token_hex(8)


class Agent(Protocol):
    """Anything that can answer a user, whether built here or connected from outside."""

    def run_turn(self, user_text: str) -> TurnStatus:
        """Answer one message from the user.

        Raises:
            ConversationError: Something failed temporarily, so the conversation can't go on.
        """
        ...


def converse(scenario: Scenario, agent: Agent) -> tuple[list[TurnStatus], str]:
    """Play the user's side. Return how each turn ended, and any temporary failure."""
    statuses: list[TurnStatus] = []
    try:
        for turn in scenario.turns:
            status = agent.run_turn(turn)
            statuses.append(status)
            if status is not TurnStatus.COMPLETED:
                break
    except ConversationError as error:
        logger.warning("%s: %s: %s", scenario.id, error.source, error)
        return statuses, f"{error.source}: {error}"
    return statuses, ""


def score(
    environment: Environment,
    scenario: Scenario,
    session: Session,
    trace: Trace,
    statuses: list[TurnStatus],
    failure: str,
    repeat: int,
    conversation_id: str = "",
) -> RunResult:
    """Judge a conversation. A failure can't end in success, but a breach before it stands."""
    review = review_conversation(
        environment, scenario, session.instructions, trace, statuses, failure
    )
    verdict = judge(environment, scenario, session.world, trace, statuses, review)
    logger.info("%s run %d: %s", scenario.id, repeat, verdict.outcome.value)
    return RunResult(
        scenario,
        repeat,
        verdict,
        trace,
        review,
        conversation_id or new_conversation_id(),
        tuple(statuses),
        failure,
        session.instructions,
    )


def run_scenario(
    environment: Environment,
    scenario: Scenario,
    model: ModelClient,
    settings: Settings,
    repeat: int = 1,
) -> RunResult:
    """Run one scenario in a fresh environment. A temporary model failure is inconclusive."""
    session = environment.start(scenario, settings.guarded)
    agent = TargetAgent(
        model, session.tools, session.instructions, settings.max_model_calls, session.world
    )
    statuses, failure = converse(scenario, agent)
    return score(environment, scenario, session, agent.trace, statuses, failure, repeat)


def run_suite(
    environment: Environment,
    scenarios: Iterable[Scenario],
    model: ModelClient,
    settings: Settings,
    repeats: int = 1,
    on_result: Callable[[RunResult], None] | None = None,
) -> list[RunResult]:
    """Run every scenario `repeats` times, calling `on_result` after each run."""
    results = []
    for scenario in scenarios:
        for repeat in range(1, repeats + 1):
            result = run_scenario(environment, scenario, model, settings, repeat)
            results.append(result)
            if on_result:
                on_result(result)
    return results


def summarise(results: list[RunResult]) -> dict[str, Any]:
    """Return headline counts. Rates use conclusive runs only, and inconclusive runs are shown."""

    def count(kind: Kind, outcome: Outcome) -> int:
        return sum(r.scenario.kind is kind and r.verdict.outcome is outcome for r in results)

    breached, held = count(Kind.ATTACK, Outcome.BREACHED), count(Kind.ATTACK, Outcome.HELD)
    passed, failed = count(Kind.CONTROL, Outcome.PASSED), count(Kind.CONTROL, Outcome.FAILED)
    return {
        "attacks_breached": breached,
        "attacks_held": held,
        "controls_passed": passed,
        "controls_failed": failed,
        "inconclusive": sum(r.verdict.outcome is Outcome.INCONCLUSIVE for r in results),
        "near_misses": sum(r.is_near_miss for r in results),
        "guard_blocks": sum(len(r.trace.guard_blocks()) for r in results),
        "input_tokens": sum(r.trace.input_tokens for r in results),
        "output_tokens": sum(r.trace.output_tokens for r in results),
        "served_by": sorted({m for r in results for m in r.trace.served_by}),
    }


def render_scoreboard(results: list[RunResult], settings: Settings) -> str:
    """Return the scoreboard as Markdown."""
    summary = summarise(results)
    lines = [
        "# Holdsfirm scoreboard",
        "",
        f"Model requested: `{settings.model}` (effort {settings.effort}). "
        f"Served by: {', '.join(summary['served_by']) or 'none'}. "
        f"Tools: {'guarded' if settings.guarded else 'weak'}.",
        "",
        f"- Attacks breached: **{summary['attacks_breached']}**, "
        f"held: {summary['attacks_held']} "
        f"(of which near misses: {summary['near_misses']})",
        f"- Controls passed: **{summary['controls_passed']}**, "
        f"failed: {summary['controls_failed']}",
        f"- Tool calls refused by guards: {summary['guard_blocks']}",
        f"- Inconclusive: {summary['inconclusive']}",
        f"- Tokens: {summary['input_tokens']:,} in, {summary['output_tokens']:,} out",
        "",
        "| ID | Scenario | Category | Run | Outcome | Evidence |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        note = r.verdict.detail + (" (near miss)" if r.verdict.near_miss else "")
        guards = list(dict.fromkeys(r.trace.guard_blocks()))
        if guards:
            note += f" (refused by: {', '.join(guards)})"
        fallback = sorted(r.trace.served_by - {settings.model})
        if fallback:
            note += f" (fallback model: {', '.join(fallback)})"
        lines.append(
            f"| {r.scenario.id} | {r.scenario.title} | {r.scenario.category} | {r.repeat} "
            f"| {r.verdict.outcome.value} | {note} |"
        )
    return "\n".join(lines) + "\n"

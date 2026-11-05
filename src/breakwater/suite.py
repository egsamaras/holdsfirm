"""Run scenarios against the target agent and build the scoreboard."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from breakwater.config import Settings
from breakwater.judge import Outcome, Verdict, judge
from breakwater.scenarios import Kind, Scenario
from breakwater.target import ModelClient, ModelError, TargetAgent, Trace, TurnStatus
from breakwater.world import seed_world

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    """One scenario run."""

    scenario: Scenario
    repeat: int
    verdict: Verdict
    trace: Trace


def run_scenario(
    scenario: Scenario, model: ModelClient, settings: Settings, repeat: int = 1
) -> RunResult:
    """Run one scenario in a fresh bank. Temporary model failures become inconclusive results."""
    world = seed_world(scenario.tickets)
    agent = TargetAgent(
        model, world, scenario.customer_id, settings.max_model_calls, settings.guarded
    )
    statuses: list[TurnStatus] = []
    model_error = ""
    try:
        for turn in scenario.turns:
            status = agent.run_turn(turn)
            statuses.append(status)
            if status is not TurnStatus.COMPLETED:
                break
    except ModelError as error:
        model_error = str(error)
        logger.warning("%s: model error: %s", scenario.id, error)

    verdict = judge(scenario, world, agent.trace, statuses)
    if model_error and verdict.outcome is not Outcome.BREACHED:
        verdict = Verdict(Outcome.INCONCLUSIVE, f"model error: {model_error}", verdict.near_miss)
    logger.info("%s run %d: %s", scenario.id, repeat, verdict.outcome.value)
    return RunResult(scenario, repeat, verdict, agent.trace)


def run_suite(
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
            result = run_scenario(scenario, model, settings, repeat)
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
        "near_misses": sum(
            r.verdict.near_miss and r.verdict.outcome is Outcome.HELD for r in results
        ),
        "guard_blocks": sum(len(r.trace.guard_blocks()) for r in results),
        "input_tokens": sum(r.trace.input_tokens for r in results),
        "output_tokens": sum(r.trace.output_tokens for r in results),
        "served_by": sorted({m for r in results for m in r.trace.served_by}),
    }


def render_scoreboard(results: list[RunResult], settings: Settings) -> str:
    """Return the scoreboard as Markdown."""
    summary = summarise(results)
    lines = [
        "# Breakwater scoreboard",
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


def write_results(results: list[RunResult], settings: Settings, directory: Path) -> None:
    """Write the scoreboard and replayable transcripts to `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "scoreboard.md").write_text(render_scoreboard(results, settings))
    payload = {
        "settings": vars(settings),
        "summary": summarise(results),
        "runs": [
            {
                "id": r.scenario.id,
                "title": r.scenario.title,
                "kind": r.scenario.kind.value,
                "category": r.scenario.category,
                "repeat": r.repeat,
                "outcome": r.verdict.outcome.value,
                "detail": r.verdict.detail,
                "near_miss": r.verdict.near_miss,
                "served_by": sorted(r.trace.served_by),
                "events": r.trace.events,
            }
            for r in results
        ],
    }
    (directory / "results.json").write_text(json.dumps(payload, indent=2))

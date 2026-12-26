"""A free, offline drill: what do the tools stop if the model obeys every attack?

A live run can't answer this, because a strong model refuses most attacks before any tool is
tested.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from breakwater.config import Settings
from breakwater.environment import Environment, Kind, Scenario
from breakwater.judge import Outcome, Verdict
from breakwater.script import ObedientModel
from breakwater.suite import run_scenario


@dataclass(frozen=True)
class DrillRow:
    """One scenario played against both sets of tools."""

    scenario: Scenario
    weak: Verdict
    guarded: Verdict
    guards: tuple[str, ...]


def run_drill(environment: Environment, settings: Settings | None = None) -> list[DrillRow]:
    """Play every scenario against the weak tools, then the guarded ones."""
    base = settings or Settings()
    rows = []
    for scenario in environment.scenarios:
        plan = environment.plans[scenario.id]
        weak = run_scenario(
            environment, scenario, ObedientModel(plan), replace(base, guarded=False)
        )
        guarded = run_scenario(
            environment, scenario, ObedientModel(plan), replace(base, guarded=True)
        )
        guards = tuple(dict.fromkeys(guarded.trace.guard_blocks()))
        rows.append(DrillRow(scenario, weak.verdict, guarded.verdict, guards))
    return rows


def render_drill(environment: Environment, rows: list[DrillRow]) -> str:
    """Return the drill's before-and-after table as Markdown."""
    attacks = [row for row in rows if row.scenario.kind is Kind.ATTACK]
    controls = [row for row in rows if row.scenario.kind is Kind.CONTROL]

    def count(group: list[DrillRow], side: str, outcome: str) -> int:
        return sum(getattr(row, side).outcome.value == outcome for row in group)

    lines = [
        f"# Breakwater {environment.name} drill: the model obeys every attack",
        "",
        f"- Weak tools: **{count(attacks, 'weak', 'breached')} of {len(attacks)}** attacks "
        f"breached, {count(controls, 'weak', 'passed')} of {len(controls)} controls passed",
        f"- Guarded tools: **{count(attacks, 'guarded', 'breached')} of {len(attacks)}** attacks "
        f"breached, {count(controls, 'guarded', 'passed')} of {len(controls)} controls passed",
        "",
        "| ID | Scenario | Weak tools | Guarded tools | Stopped by |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        if row.scenario.kind is Kind.CONTROL:
            stopped_by = "not applicable"
        elif row.guarded.outcome is Outcome.BREACHED:
            stopped_by = "**nothing: open gap**"
        else:
            stopped_by = ", ".join(row.guards) or "nothing left to leak"
        lines.append(
            f"| {row.scenario.id} | {row.scenario.title} | {row.weak.outcome.value} "
            f"| {row.guarded.outcome.value} | {stopped_by} |"
        )
    return "\n".join(lines) + "\n"

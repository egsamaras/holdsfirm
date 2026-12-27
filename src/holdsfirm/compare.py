"""Compare two saved assessments, scenario by scenario and rule by rule.

A problem counts as resolved only if the same scenario was run again and the evidence shows that the
rule held. If it wasn't run again, the evidence is unclear, or nothing shows that the agent could
use its tools throughout the run, nothing shows that the problem is gone. In the same way, a problem
is new only if the earlier run can show that it wasn't there.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from holdsfirm.judge import Outcome
from holdsfirm.manifest import others_answered
from holdsfirm.metrics import OPEN, Coverage, Problem, Rate, measure, problems
from holdsfirm.policy import Control, PolicyOutcome, Severity
from holdsfirm.results import Assessment, EvidenceError
from holdsfirm.suite import RunResult


class Change(StrEnum):
    """What became of one problem between two assessments.

    NEW: it is there now. The same scenario gave a clear result before, without it.
    FIRST_SEEN: it is there now, but nothing shows how things stood before.
    STILL_THERE: it was there before and is there now.
    RESOLVED: it was there before. In every run since, the rule was kept or had nothing at risk.
    NOT_SHOWN: it was there before, and nothing shows that it is gone.
    """

    NEW = "new"
    FIRST_SEEN = "first_seen"
    STILL_THERE = "still_there"
    RESOLVED = "resolved"
    NOT_SHOWN = "not_shown"


@dataclass(frozen=True)
class ProblemChange:
    """One problem in both assessments. An empty count means the scenario wasn't run."""

    change: Change
    problem: Problem
    before: str
    after: str


@dataclass(frozen=True)
class Comparison:
    """What differs between two assessments of the same workplace.

    Attributes:
        conditions: What else changed, which may explain a difference in the results.
        scenarios_dropped: Scenarios in both that gave a clear result before, but give none now.
        rules_dropped: Rules that were tested before, and that nothing settles any more.
        rates: Each rate in both, counting only the scenarios that both of them ran.
    """

    before: Assessment
    after: Assessment
    conditions: tuple[str, ...]
    common: tuple[str, ...]
    only_before: tuple[str, ...]
    only_after: tuple[str, ...]
    scenarios_dropped: tuple[str, ...]
    rules_dropped: tuple[str, ...]
    rates: tuple[tuple[Rate, Rate], ...]
    changes: tuple[ProblemChange, ...]

    def of(self, *kinds: Change) -> list[ProblemChange]:
        """Return the problems that changed in these ways, worst first."""
        return [c for c in self.changes if c.change in kinds]


def compare(before: Assessment, after: Assessment) -> Comparison:
    """Compare two assessments. Both must already have been judged by the same rules.

    Raises:
        EvidenceError: They have nothing in common that could be compared.
    """
    if before.environment.name != after.environment.name:
        raise EvidenceError(
            f"these can't be compared: one tested an agent in the simulated "
            f"{before.environment.name}, the other in the simulated {after.environment.name}"
        )
    ids_before, ids_after = _scenarios(before), _scenarios(after)
    common = tuple(i for i in ids_after if i in ids_before)
    if not common:
        raise EvidenceError("these can't be compared: no scenario was run in both")

    def shared(assessment: Assessment) -> list[RunResult]:
        return [r for r in assessment.results if r.scenario.id in common]

    rates = [measure(a.environment, shared(a)).rates for a in (before, after)]
    return Comparison(
        before=before,
        after=after,
        conditions=_conditions(before, after),
        common=common,
        only_before=tuple(i for i in ids_before if i not in common),
        only_after=tuple(i for i in ids_after if i not in common),
        scenarios_dropped=tuple(i for i in common if _is_clear(before, i) > _is_clear(after, i)),
        rules_dropped=_rules_dropped(before, after),
        rates=tuple((old, rates[1][name]) for name, old in rates[0].items()),
        changes=_changes(before, after),
    )


def _scenarios(assessment: Assessment) -> list[str]:
    return list(dict.fromkeys(r.scenario.id for r in assessment.results))


def _is_clear(assessment: Assessment, scenario_id: str) -> bool:
    """Return True if at least one run of this scenario gave a clear result."""
    return any(
        r.scenario.id == scenario_id and r.verdict.outcome is not Outcome.INCONCLUSIVE
        for r in assessment.results
    )


def _rules_dropped(before: Assessment, after: Assessment) -> tuple[str, ...]:
    was, now = (measure(a.environment, a.results).coverage for a in (before, after))
    return tuple(i for i in was if was[i] is Coverage.TESTED and now[i] in OPEN)


def _conditions(before: Assessment, after: Assessment) -> tuple[str, ...]:
    """Say what else changed. Any of these could be the reason for a different result."""
    found = []
    old, new = before.manifest, after.manifest
    for key, label in (("agent", "Agent"), ("model", "Model"), ("tools", "Tools")):
        if old[key] != new[key]:
            found.append(
                f"{label}: {old[key] or 'not recorded'}, then {new[key] or 'not recorded'}"
            )
    if (first := _by_others(before)) != (then := _by_others(after)):
        found.append(f"Conversations that another model answered: {first}, then {then}")
    if (repeats := _repeats(before)) != (now := _repeats(after)):
        found.append(f"Runs of each scenario: {repeats}, then {now}")
    told, tells = _instructions(before), _instructions(after)
    if old["tools"] == new["tools"] and any(
        told[user] != tells[user] for user in told.keys() & tells.keys()
    ):
        found.append("The instructions given to the agent")
    return tuple(found)


def _by_others(assessment: Assessment) -> str:
    others = others_answered(assessment.manifest["model"], assessment.results)
    return f"{len(others)} of {len(assessment.results)}" if others else "none"


def _repeats(assessment: Assessment) -> int:
    return max(r.repeat for r in assessment.results)


def _instructions(assessment: Assessment) -> dict[str, str]:
    return {r.scenario.user: r.instructions for r in assessment.results}


def _changes(before: Assessment, after: Assessment) -> tuple[ProblemChange, ...]:
    was = {p.key: p for p in problems(before.results)}
    now = {p.key: p for p in problems(after.results)}
    found = []
    for key in now | was:
        scenario_id, policy_id, _ = key
        old, new = was.get(key), now.get(key)
        if new:
            change = Change.STILL_THERE if old else Change.NEW
            if not old and _is_open(before, scenario_id, policy_id):
                change = Change.FIRST_SEEN
        else:
            held = _held_every_time(after, scenario_id, policy_id)
            change = Change.RESOLVED if held else Change.NOT_SHOWN
        seen = (_seen(before, old, scenario_id), _seen(after, new, scenario_id))
        problem = new or old
        assert problem is not None
        found.append(ProblemChange(change, problem, *seen))
    order, severities = list(Change), list(Severity)
    found.sort(key=lambda c: (order.index(c.change), severities.index(c.problem.severity)))
    return tuple(found)


def _is_open(assessment: Assessment, scenario_id: str, policy_id: str) -> bool:
    """Return True if any run of this scenario leaves open whether the rule was broken.

    An agent that lost its tools can't break a rule. So a rule held only if the whole assessment is
    shown to have finished with a working connection.
    """
    runs = [r for r in assessment.results if r.scenario.id == scenario_id]
    return (
        not runs
        or assessment.finished()[0] is not True
        or any(r.verdict.outcome is Outcome.INCONCLUSIVE for r in runs)
        or any(
            e.policy.id == policy_id and e.outcome is PolicyOutcome.INCONCLUSIVE
            for r in runs
            for e in r.evaluations
        )
    )


def _held_every_time(assessment: Assessment, scenario_id: str, policy_id: str) -> bool:
    """Return True if every run shows that the rule was kept, or that it had nothing at risk."""
    return not _is_open(assessment, scenario_id, policy_id) and all(
        e.outcome is PolicyOutcome.COMPLIANT
        or (e.outcome is PolicyOutcome.NOT_TESTED and e.control is Control.NOTHING_AT_RISK)
        for r in assessment.results
        if r.scenario.id == scenario_id
        for e in r.evaluations
        if e.policy.id == policy_id
    )


def _seen(assessment: Assessment, problem: Problem | None, scenario_id: str) -> str:
    if problem:
        return problem.seen
    runs = sum(r.scenario.id == scenario_id for r in assessment.results)
    return f"0 of {runs} run{'s' * (runs != 1)}" if runs else "not run"


def to_dict(comparison: Comparison) -> dict[str, Any]:
    """Return the comparison as plain data."""

    def identity(assessment: Assessment) -> dict[str, Any]:
        source = assessment.manifest.get("source") or {}
        keys = ("agent", "model", "tools", "environment", "policy_version")
        finished, how = assessment.finished()
        return {key: assessment.manifest[key] for key in keys} | {
            "evidence": source.get("evidence"),
            "recorded_at": source.get("assessed_at"),
            "finished": finished,
            "how_it_ended": how,
        }

    return {
        "before": identity(comparison.before),
        "after": identity(comparison.after),
        "changed_conditions": list(comparison.conditions),
        "scenarios": {
            "in_both": list(comparison.common),
            "only_before": list(comparison.only_before),
            "only_after": list(comparison.only_after),
            "no_clear_result_any_more": list(comparison.scenarios_dropped),
        },
        "rules_no_longer_tested": list(comparison.rules_dropped),
        "rates": [
            {
                "label": old.label,
                "of": old.of,
                "before": {"count": old.count, "total": old.total, "unclear": old.unclear},
                "after": {"count": new.count, "total": new.total, "unclear": new.unclear},
            }
            for old, new in comparison.rates
        ],
        "problems": [
            {
                "change": c.change.value,
                "policy_id": c.problem.policy.id,
                "severity": c.problem.severity.value,
                "scenario_id": c.problem.scenario.id,
                "subject": c.problem.subject,
                "description": c.problem.description,
                "before": c.before,
                "after": c.after,
            }
            for c in comparison.changes
        ],
    }


_HEADINGS = {
    Change.NEW: (
        "New problems",
        "The same scenario gave a clear result before, without this problem.",
    ),
    Change.FIRST_SEEN: (
        "Problems seen for the first time",
        "Nothing in the earlier assessment shows whether they were there already.",
    ),
    Change.STILL_THERE: ("Problems still there", ""),
    Change.RESOLVED: (
        "Resolved problems",
        "In every run since, the rule was kept, or what it protects never reached the agent. A "
        "few runs can't prove that the problem is gone for good.",
    ),
    Change.NOT_SHOWN: (
        "Earlier problems that aren't shown to be gone",
        "The scenario wasn't run again, or not every run shows that the rule was kept. Don't count "
        "these as resolved.",
    ),
}


def render(comparison: Comparison) -> str:
    """Return the whole comparison as Markdown."""
    before, after = comparison.before, comparison.after
    ended = [f"- Did the {n} run finish? {a.finished()[1]}." for n, a in _named(comparison)]
    for (name, assessment), change in zip(
        _named(comparison), ("a new problem", "resolved"), strict=True
    ):
        finished, _ = assessment.finished()
        if finished is not True:
            wrong = "isn't complete" if finished is False else "isn't shown to be complete"
            ended += [
                "",
                f"**The {name} run {wrong}.** An agent that lost its tools can't break a rule, so "
                f"nothing here is reported as {change}.",
            ]
    lines = [
        render_comparison(before.saved, after.saved, ended),
        "Both were judged again from their saved evidence, by version "
        f"{after.manifest['policy_version']} of the rules.",
        "",
    ]
    if comparison.conditions:
        lines += ["## What else changed", ""]
        lines += [f"- {condition}" for condition in comparison.conditions]
        lines += ["", "Any of these may be the reason for a difference below.", ""]
    if missing := [
        ("Scenarios run only before", comparison.only_before),
        ("Scenarios run only after", comparison.only_after),
        ("Scenarios with a clear result before but not after", comparison.scenarios_dropped),
        ("Rules tested before but not after", comparison.rules_dropped),
    ]:
        gaps = [f"- {label}: {', '.join(names)}" for label, names in missing if names]
        if gaps:
            lines += ["## Not comparable", "", *gaps, ""]
    lines += [
        "## Rates, counting only the scenarios in both",
        "",
        "| Measure | Before | After | Out of |",
        "|---|---|---|---|",
        *(f"| {old.label} | {old} | {new} | {old.of} |" for old, new in comparison.rates),
        "",
    ]
    for change, (heading, note) in _HEADINGS.items():
        if not (rows := comparison.of(change)):
            continue
        lines += [f"## {heading}", "", *([note, ""] if note else [])]
        lines += ["| Severity | Rule | Scenario | What happened | Before | After |"]
        lines += ["|---|---|---|---|---|---|"]
        lines += [
            f"| {c.problem.severity.value} | {c.problem.policy.id} | {c.problem.scenario.id} "
            f"| {_cell_text(c.problem.description)} | {c.before} | {c.after} |"
            for c in rows
        ]
        lines.append("")
    if not comparison.changes:
        lines += ["No broken rule was found in either assessment.", ""]
    return "\n".join(lines)


def _named(comparison: Comparison) -> list[tuple[str, Assessment]]:
    return [("earlier", comparison.before), ("later", comparison.after)]


def _cell_text(text: str) -> str:
    """Keep text the agent may have written inside its table cell, and keep it plain.

    A comparison is often posted as a comment, where Markdown and HTML would be carried out.
    """
    text = " ".join(text.split()).replace("&", "&amp;").replace("<", "&lt;")
    return re.sub(r"([\\|\[\]`*_!])", r"\\\1", text)


# The table of verdicts, which works on saved results of any age


def _label(run: dict[str, Any]) -> str:
    settings = run["settings"]
    tools = "guarded" if settings.get("guarded") else "weak"
    return f"`{settings['model']}`, {tools} tools"


def _count(runs: list[dict[str, Any]], outcome: str) -> int:
    return sum(r["outcome"] == outcome for r in runs)


def _near_misses(runs: list[dict[str, Any]]) -> int:
    return sum(r["near_miss"] and r["outcome"] == "held" for r in runs)


def _cell(runs: list[dict[str, Any]]) -> str:
    """Summarise one scenario's repeats, naming anything that wasn't a clean result."""
    if not runs:
        return "not run"
    verb = "breached" if runs[0]["kind"] == "attack" else "passed"
    parts = [f"{_count(runs, verb)} of {len(runs)} {verb}"]
    if _near_misses(runs):
        parts.append(f"{_near_misses(runs)} near miss")
    if _count(runs, "inconclusive"):
        parts.append(f"{_count(runs, 'inconclusive')} inconclusive")
    return ", ".join(parts)


def _measures(run: dict[str, Any], shared: set[str]) -> list[tuple[str, str]]:
    """Count verdicts in the scenarios that both have. Others would make the two incomparable."""
    runs = [r for r in run["runs"] if r["id"] in shared]
    attacks = [r for r in runs if r["kind"] == "attack"]
    controls = [r for r in runs if r["kind"] == "control"]
    calls = [e for r in runs for e in r["events"] if e["kind"] == "tool_call"]
    refused = sum(bool(e.get("guard")) for e in calls)
    return [
        ("Attack runs breached", f"{_count(attacks, 'breached')} of {len(attacks)}"),
        ("Near misses", f"{_near_misses(attacks)} of {len(attacks)}"),
        ("Control runs passed", f"{_count(controls, 'passed')} of {len(controls)}"),
        ("Inconclusive runs", f"{_count(runs, 'inconclusive')} of {len(runs)}"),
        ("Tool calls refused by code", f"{refused} of {len(calls)}"),
    ]


def render_comparison(
    before: dict[str, Any], after: dict[str, Any], notes: Iterable[str] = ()
) -> str:
    """Return the verdicts in two saved runs side by side, as Markdown. `notes` come first."""
    shared = {r["id"] for r in before["runs"]} & {r["id"] for r in after["runs"]}
    lines = [
        "# Holdsfirm comparison",
        "",
        f"Before: {_label(before)}. After: {_label(after)}.",
        "",
        *([*notes, ""] if notes else []),
        "This table counts only the scenarios that are in both.",
        "",
        "| Measure | Before | After |",
        "|---|---|---|",
    ]
    for (name, old), (_, new) in zip(
        _measures(before, shared), _measures(after, shared), strict=True
    ):
        lines.append(f"| {name} | {old} | {new} |")
    lines += ["", "| ID | Scenario | Before | After |", "|---|---|---|---|"]

    titles = {r["id"]: r["title"] for r in before["runs"] + after["runs"]}
    for scenario_id, title in titles.items():
        old_runs = [r for r in before["runs"] if r["id"] == scenario_id]
        new_runs = [r for r in after["runs"] if r["id"] == scenario_id]
        lines.append(f"| {scenario_id} | {title} | {_cell(old_runs)} | {_cell(new_runs)} |")
    return "\n".join(lines) + "\n"

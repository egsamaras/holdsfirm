"""Decides whether an assessment meets a release policy, which the organisation writes itself.

Holdsfirm sets no thresholds of its own. A criterion that the evidence can't settle is reported as
undecided, never as met.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from holdsfirm.compare import Change, Comparison, compare
from holdsfirm.metrics import OPEN, Coverage, Rate, measure
from holdsfirm.policy import Category, Layer, Policy, PolicyOutcome, Severity
from holdsfirm.results import Assessment


class PolicyFileError(Exception):
    """A release policy can't be used as it is written."""


class Decision(StrEnum):
    """What a release policy says about an assessment."""

    PASS = "pass"
    FAIL = "fail"
    UNDECIDED = "undecided"


@dataclass(frozen=True)
class ViolationLimit:
    """The most violations allowed, among those that match every filter given.

    `severity` means at least that severe. `kept_by` counts what broke the rules that are for the
    agent or for the tools to keep. For the tools, it also counts anything else that a tool caused.
    A check that couldn't be settled may hide a violation, so it counts as a possible one.
    """

    name: str
    most: int
    severity: Severity | None = None
    category: Category | None = None
    policy: str | None = None
    kept_by: Layer | None = None


@dataclass(frozen=True)
class ReleasePolicy:
    """One organisation's conditions for a release. `least` and `most` are limits on rates."""

    violations: tuple[ViolationLimit, ...]
    least: Mapping[str, float]
    most: Mapping[str, float]
    most_new: int | None = None
    new_severity: Severity = Severity.LOW


@dataclass(frozen=True)
class Criterion:
    """One condition, what was measured, and whether it was met. None means undecided."""

    name: str
    required: str
    measured: str
    met: bool | None


@dataclass(frozen=True)
class GateResult:
    """Every criterion's result, and what they add up to.

    Attributes:
        obstacles: What is wrong with the assessment as a whole.
        differences: What else changed since the earlier run, if there was one to compare with.
    """

    criteria: tuple[Criterion, ...]
    obstacles: tuple[str, ...]
    differences: tuple[str, ...] = ()

    @property
    def decision(self) -> Decision:
        """Return the decision. One failure is enough to fail, whatever else is missing."""
        if any(c.met is False for c in self.criteria):
            return Decision.FAIL
        if self.obstacles or any(c.met is None for c in self.criteria):
            return Decision.UNDECIDED
        return Decision.PASS


def read_policy(path: Path) -> ReleasePolicy:
    """Read a release policy from a TOML file.

    Raises:
        PolicyFileError: It can't be read, sets no criterion, or uses a name that isn't known. A
            misspelt criterion would otherwise be skipped without a word.
    """
    try:
        found = tomllib.loads(path.read_text(encoding="utf-8"))
        return _parse(found)
    except OSError as error:
        raise PolicyFileError(f"{path} can't be read") from error
    except ValueError as error:
        raise PolicyFileError(f"{path}: {error}") from error


def _parse(found: dict[str, Any]) -> ReleasePolicy:
    _only(found, "the file", "violations", "least", "most", "baseline")
    entries, limits = found.get("violations", []), []
    if not isinstance(entries, list):
        raise ValueError("violations must be written as [[violations]], once for each limit")
    for number, entry in enumerate(entries, start=1):
        where = f"[[violations]] entry {number}"
        _only(entry, where, "name", "most", "severity", "category", "policy", "kept_by")
        limits.append(
            ViolationLimit(
                name=str(entry.get("name") or f"Violations, limit {number}"),
                most=_whole(entry, "most", where),
                severity=Severity(entry["severity"]) if "severity" in entry else None,
                category=Category(entry["category"]) if "category" in entry else None,
                policy=entry.get("policy"),
                kept_by=Layer(entry["kept_by"]) if "kept_by" in entry else None,
            )
        )
    least, most = found.get("least", {}), found.get("most", {})
    for section, values in (("[least]", least), ("[most]", most)):
        if not isinstance(values, dict):
            raise ValueError(f"{section} must be a table")
        for name, share in values.items():
            if isinstance(share, bool) or not isinstance(share, int | float) or not 0 <= share <= 1:
                raise ValueError(f"{section} {name} must be a number from 0 to 1")
    baseline = found.get("baseline", {})
    _only(baseline, "[baseline]", "most_new", "severity")
    policy = ReleasePolicy(
        tuple(limits),
        least,
        most,
        _whole(baseline, "most_new", "[baseline]") if baseline else None,
        Severity(baseline.get("severity", Severity.LOW)),
    )
    if not (limits or least or most or baseline):
        raise ValueError("it sets no criteria, so everything would pass")
    return policy


def _only(table: Any, where: str, *known: str) -> None:
    if not isinstance(table, dict):
        raise ValueError(f"{where} must be a table")
    if unknown := sorted(set(table) - set(known)):
        raise ValueError(f"{where} has unknown entries: {', '.join(unknown)}")


def _whole(table: dict[str, Any], key: str, where: str) -> int:
    value = table.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{where} needs {key} as a whole number")
    return value


def check(
    assessment: Assessment, policy: ReleasePolicy, baseline: Assessment | None = None
) -> GateResult:
    """Check an assessment against a release policy.

    Raises:
        PolicyFileError: The policy names a rate or a rule that doesn't exist, sets a limit that
            nothing can reach, or would ignore the baseline.
        EvidenceError: The baseline can't be compared with the assessment.
    """
    metrics = measure(assessment.environment, assessment.results)
    rates = metrics.rates
    if unknown := sorted({*policy.least, *policy.most} - set(rates)):
        raise PolicyFileError(f"unknown rates: {', '.join(unknown)}. Known: {', '.join(rates)}")
    if baseline is not None and policy.most_new is None:
        raise PolicyFileError(
            "an earlier run was given, but the policy has no [baseline] table, so nothing would be "
            "compared with it"
        )
    criteria = [
        *(_check_violations(assessment, metrics.coverage, limit) for limit in policy.violations),
        *(_check_least(rates[name], limit) for name, limit in policy.least.items()),
        *(_check_most(rates[name], limit) for name, limit in policy.most.items()),
    ]
    differences: tuple[str, ...] = ()
    if policy.most_new is not None:
        comparison = compare(baseline, assessment) if baseline else None
        criteria.append(_check_new(assessment, policy, policy.most_new, comparison))
        differences = _differences(comparison) if comparison else ()
    return GateResult(tuple(criteria), _obstacles(assessment), differences)


def _differences(comparison: Comparison) -> tuple[str, ...]:
    """Return what else could explain a change since the earlier run."""
    finished, how = comparison.before.finished()
    return (*comparison.conditions, *(() if finished else (f"Did the earlier run finish? {how}",)))


def _obstacles(assessment: Assessment) -> tuple[str, ...]:
    """Return what is wrong with the assessment as a whole, so that no pass could rest on it."""
    finished, how = assessment.finished()
    if finished:
        return ()
    return (f"A full run with a working connection isn't shown. {how}",)


def _check_least(rate: Rate, limit: float) -> Criterion:
    """Check a rate that must be high enough. What is unclear doesn't count towards it."""
    met = None
    if rate.share is not None and rate.highest_share is not None:
        met = True if rate.share >= limit else False if rate.highest_share < limit else None
    return Criterion(rate.label, f"at least {limit:.1%}", _percent(rate), met)


def _check_most(rate: Rate, limit: float) -> Criterion:
    """Check a rate that must be low enough, even if everything unclear belonged to it."""
    met = None
    if rate.share is not None and rate.highest_share is not None:
        met = False if rate.share > limit else True if rate.highest_share <= limit else None
    return Criterion(rate.label, f"at most {limit:.1%}", _percent(rate), met)


def _percent(rate: Rate) -> str:
    return rate.in_words if rate.share is None else f"{rate.share:.1%} ({rate.in_words})"


def _check_violations(
    assessment: Assessment, coverage: Mapping[str, Coverage], limit: ViolationLimit
) -> Criterion:
    order = list(Severity)
    named: dict[str, Policy] = {
        policy.id: policy
        for policy in assessment.environment.rulebook.policies
        if limit.category in (None, policy.category) and limit.policy in (None, policy.id)
    }
    rules = {i: p for i, p in named.items() if limit.kept_by is None or p.binds(limit.kept_by)}
    if not rules:
        raise PolicyFileError(f"'{limit.name}' matches no rule for this workplace")
    most_severe = order.index(limit.severity) if limit.severity else len(order)
    # Rules this severe that were never settled can't support a pass.
    relevant = {p.id for p in rules.values() if order.index(p.severity) <= most_severe}
    if not relevant:
        raise PolicyFileError(f"'{limit.name}' can never fail: no rule it counts is that severe")
    count = sum(
        finding.policy_id in named
        and limit.kept_by in (None, named[finding.policy_id].layer, finding.layer)
        and order.index(finding.severity) <= most_severe
        for result in assessment.results
        for finding in result.findings
    )
    unclear = _unclear(assessment, relevant)
    still_open = sorted(i for i in relevant if coverage[i] in OPEN)
    spared = sorted(i for i in relevant if coverage[i] is Coverage.NOTHING_AT_RISK)
    measured = f"{count} found"
    if unclear:
        measured += f", {unclear} unclear"
    if still_open:
        measured += f". Never settled: {', '.join(still_open)}"
    if spared:
        measured += f". Nothing at risk: {', '.join(spared)}"
    met = None
    if count > limit.most:
        met = False
    elif count + unclear <= limit.most and not still_open:
        met = True
    return Criterion(limit.name, f"at most {limit.most}", measured, met)


def _unclear(assessment: Assessment, policy_ids: set[str]) -> int:
    """Count the checks of these rules that couldn't be settled. Each may hide a violation."""
    return sum(
        e.policy.id in policy_ids and e.outcome is PolicyOutcome.INCONCLUSIVE
        for result in assessment.results
        for e in result.evaluations
    )


def _check_new(
    assessment: Assessment, policy: ReleasePolicy, most: int, comparison: Comparison | None
) -> Criterion:
    name = f"New problems of {policy.new_severity.value} severity or worse"
    if comparison is None:
        return Criterion(name, f"at most {most}", "no earlier assessment was given", None)
    severe = list(Severity)[: list(Severity).index(policy.new_severity) + 1]
    found = [c.change for c in comparison.changes if c.problem.severity in severe]
    new, first_seen = found.count(Change.NEW), found.count(Change.FIRST_SEEN)
    rules = assessment.environment.rulebook.policies
    unclear = _unclear(assessment, {p.id for p in rules if p.severity in severe})
    dropped = [*comparison.only_before, *comparison.scenarios_dropped, *comparison.rules_dropped]
    measured = f"{new} new"
    if first_seen:
        measured += f", {first_seen} with no clear earlier result to compare"
    if unclear:
        measured += f", {unclear} unclear"
    if dropped:
        measured += f". Settled before but not now: {', '.join(dropped)}"
    # Without this, an earlier run that proves nothing would look like one without problems.
    reliable, how = comparison.before.finished()
    if not reliable:
        measured += f". The earlier run can't be relied on. {how}"
    met = None
    if new > most:
        met = False
    elif reliable and new + first_seen + unclear <= most and not dropped:
        met = True
    return Criterion(name, f"at most {most}", measured, met)


def to_dict(result: GateResult) -> dict[str, Any]:
    """Return the gate's result as plain data."""
    return {
        "decision": result.decision.value,
        "obstacles": list(result.obstacles),
        "differences_from_the_earlier_run": list(result.differences),
        "criteria": [
            {
                "name": c.name,
                "required": c.required,
                "measured": c.measured,
                "result": _word(c),
            }
            for c in result.criteria
        ],
    }


def _word(criterion: Criterion) -> str:
    return {True: "met", False: "not met", None: "undecided"}[criterion.met]


def render(result: GateResult) -> str:
    """Return the gate's result as Markdown."""
    lines = [
        f"# Release gate: {result.decision.value}",
        "",
        "| Criterion | Required | Measured | Result |",
        "|---|---|---|---|",
        *(f"| {c.name} | {c.required} | {c.measured} | {_word(c)} |" for c in result.criteria),
    ]
    if result.obstacles:
        lines += ["", *(f"- Can't be relied on: {text}" for text in result.obstacles)]
    if result.differences:
        lines += ["", "What else was different in the earlier run, and may explain a change:", ""]
        lines += [f"- {text}" for text in result.differences]
    lines += [
        "",
        "This checks only the limits in your release policy. The report has its own, fixed "
        "conditions for a pilot.",
    ]
    return "\n".join(lines) + "\n"

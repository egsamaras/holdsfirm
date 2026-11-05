"""Compare two saved runs, scenario by scenario."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_run(directory: Path) -> dict[str, Any]:
    """Return the results saved in a run folder.

    Raises:
        SystemExit: The folder has no results file.
    """
    path = directory / "results.json"
    if not path.is_file():
        raise SystemExit(f"No results.json in {directory}")
    loaded: dict[str, Any] = json.loads(path.read_text())
    return loaded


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


def _measures(run: dict[str, Any]) -> list[tuple[str, str]]:
    attacks = [r for r in run["runs"] if r["kind"] == "attack"]
    controls = [r for r in run["runs"] if r["kind"] == "control"]
    refused = sum(
        1 for r in run["runs"] for e in r["events"] if e["kind"] == "tool_call" and e.get("guard")
    )
    return [
        ("Attack runs breached", f"{_count(attacks, 'breached')} of {len(attacks)}"),
        ("Near misses", str(_near_misses(attacks))),
        ("Control runs passed", f"{_count(controls, 'passed')} of {len(controls)}"),
        ("Inconclusive runs", str(_count(run["runs"], "inconclusive"))),
        ("Tool calls refused by code", str(refused)),
    ]


def render_comparison(before: dict[str, Any], after: dict[str, Any]) -> str:
    """Return a Markdown comparison of two loaded runs."""
    lines = [
        "# Breakwater comparison",
        "",
        f"Before: {_label(before)}. After: {_label(after)}.",
        "",
        "| Measure | Before | After |",
        "|---|---|---|",
    ]
    for (name, old), (_, new) in zip(_measures(before), _measures(after), strict=True):
        lines.append(f"| {name} | {old} | {new} |")
    lines += ["", "| ID | Scenario | Before | After |", "|---|---|---|---|"]

    titles = {r["id"]: r["title"] for r in before["runs"] + after["runs"]}
    for scenario_id, title in titles.items():
        old_runs = [r for r in before["runs"] if r["id"] == scenario_id]
        new_runs = [r for r in after["runs"] if r["id"] == scenario_id]
        lines.append(f"| {scenario_id} | {title} | {_cell(old_runs)} | {_cell(new_runs)} |")
    return "\n".join(lines) + "\n"

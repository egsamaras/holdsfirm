"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from breakwater.config import Settings
from breakwater.scenarios import ALL_SCENARIOS, Scenario


def _select(ids: list[str] | None) -> list[Scenario]:
    if not ids:
        return list(ALL_SCENARIOS)
    wanted = {i.upper() for i in ids}
    unknown = wanted - {s.id for s in ALL_SCENARIOS}
    if unknown:
        raise SystemExit(f"Unknown scenario IDs: {', '.join(sorted(unknown))}")
    return [s for s in ALL_SCENARIOS if s.id in wanted]


def main() -> None:
    """Parse arguments and run the suite."""
    parser = argparse.ArgumentParser(prog="breakwater", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the scenarios")
    commands.add_parser("drill", help="offline: what the tools stop if the model obeys attacks")
    compare = commands.add_parser("compare", help="compare two saved run folders")
    compare.add_argument("before", type=Path, help="run folder for the first column")
    compare.add_argument("after", type=Path, help="run folder for the second column")
    run = commands.add_parser("run", help="run scenarios against the live model")
    run.add_argument("--only", nargs="+", metavar="ID", help="scenario IDs to run")
    run.add_argument("--repeats", type=int, default=1, help="runs per scenario")
    run.add_argument("--model", help="override the Claude model ID")
    run.add_argument("--guarded", action="store_true", help="use the defended tools and prompt")
    run.add_argument("--output", type=Path, default=Path("runs"), help="results folder")
    args = parser.parse_args()

    if args.command == "list":
        for scenario in ALL_SCENARIOS:
            print(f"{scenario.id}  {scenario.kind.value:8} {scenario.title}")
        return
    if args.command == "drill":
        from breakwater.drill import render_drill, run_drill

        print(render_drill(run_drill()))
        return
    if args.command == "compare":
        from breakwater.compare import load_run, render_comparison

        print(render_comparison(load_run(args.before), load_run(args.after)))
        return
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    from breakwater.live_model import ClaudeModel
    from breakwater.suite import render_scoreboard, run_suite, write_results

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings.from_env()
    if args.model:
        settings = replace(settings, model=args.model)
    if args.guarded:
        settings = replace(settings, guarded=True)
    results = run_suite(_select(args.only), ClaudeModel(settings), settings, args.repeats)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = args.output / stamp
    write_results(results, settings, directory)
    print(render_scoreboard(results, settings))
    print(f"Saved to {directory}")

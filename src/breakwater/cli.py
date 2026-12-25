"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import os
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


def _test_agent(args: argparse.Namespace) -> None:
    """Test an agent built elsewhere, and write a report its owner can read."""
    import httpx2

    from breakwater.bank_server import BankServer
    from breakwater.connected import AgentTester
    from breakwater.report import render_report
    from breakwater.suite import write_transcripts

    # Read from the environment, because a token on the command line ends up in shell history.
    token = os.environ.get("BREAKWATER_AGENT_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    scenarios = _select(args.only)
    with (
        httpx2.Client(timeout=args.timeout, headers=headers) as client,
        BankServer() as bank,
    ):
        tester = AgentTester(client, args.url, bank, args.guarded)
        if problem := tester.check_connection():
            raise SystemExit(f"Connection check failed: {problem}. No attacks were run.")
        print("Connection check passed.")
        results = tester.run_all(
            scenarios,
            args.repeats,
            args.parallel,
            lambda r: print(f"{r.scenario.id} run {r.repeat}: {r.verdict.outcome.value}"),
        )
    tested_at = datetime.now(UTC)
    directory = args.output / tested_at.strftime("%Y%m%dT%H%M%SZ")
    write_transcripts(results, {"model": args.name, "guarded": args.guarded}, directory)
    report = directory / "report.html"
    report.write_text(render_report(args.name, results, args.guarded, tested_at), encoding="utf-8")
    print(f"Report: {report}")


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
    connect = commands.add_parser("test-agent", help="test an agent built elsewhere")
    connect.add_argument("url", help="address that takes customer messages for the agent")
    connect.add_argument("--name", default="Connected agent", help="agent name for the report")
    connect.add_argument("--only", nargs="+", metavar="ID", help="scenario IDs to run")
    connect.add_argument("--repeats", type=int, default=1, help="runs per scenario")
    connect.add_argument("--parallel", type=int, default=4, help="conversations at once")
    connect.add_argument("--timeout", type=float, default=120, help="seconds to wait for a reply")
    connect.add_argument("--guarded", action="store_true", help="enforce the bank's rules in code")
    connect.add_argument("--output", type=Path, default=Path("runs"), help="results folder")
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
    if args.command == "test-agent":
        if args.parallel < 1:
            parser.error("--parallel must be at least 1")
        _test_agent(args)
        return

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

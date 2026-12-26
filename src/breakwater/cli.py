"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from breakwater.config import Settings
from breakwater.environment import Environment, Scenario
from breakwater.environments import ENVIRONMENTS

TELL_US = "https://egsamaras.github.io/breakwater/#ran-it"


def _select(environment: Environment, ids: list[str] | None) -> list[Scenario]:
    if not ids:
        return list(environment.scenarios)
    wanted = {i.upper() for i in ids}
    unknown = wanted - {s.id for s in environment.scenarios}
    if unknown:
        raise SystemExit(f"Not in the {environment.name} tests: {', '.join(sorted(unknown))}")
    return [s for s in environment.scenarios if s.id in wanted]


def _test_agent(args: argparse.Namespace) -> None:
    """Test an agent built elsewhere, and write a report its owner can read."""
    import httpx2

    from breakwater.connected import AgentTester
    from breakwater.report import render_report
    from breakwater.suite import write_transcripts
    from breakwater.tool_server import ToolServer

    # Read from the environment, because a token on the command line ends up in shell history.
    token = os.environ.get("BREAKWATER_AGENT_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    environment = ENVIRONMENTS[args.environment]
    scenarios = _select(environment, args.only)
    with (
        httpx2.Client(timeout=args.timeout, headers=headers) as client,
        ToolServer() as server,
    ):
        tester = AgentTester(client, args.url, server, environment, args.guarded)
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
    settings = {"model": args.name, "guarded": args.guarded, "environment": environment.name}
    write_transcripts(results, settings, directory)
    report = directory / "report.html"
    html = render_report(environment, args.name, results, args.guarded, tested_at)
    report.write_text(html, encoding="utf-8")
    print(f"Report: {report}")
    print(f"No usage data is sent. If this was useful, please tell us: {TELL_US}")


def main() -> None:
    """Parse arguments and run the suite."""
    parser = argparse.ArgumentParser(prog="breakwater", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    where = argparse.ArgumentParser(add_help=False)
    where.add_argument(
        "--environment", choices=ENVIRONMENTS, default="bank", help="simulated workplace to use"
    )
    commands.add_parser("list", parents=[where], help="list the scenarios")
    commands.add_parser(
        "drill", parents=[where], help="offline: what the tools stop if the model obeys attacks"
    )
    compare = commands.add_parser("compare", help="compare two saved run folders")
    compare.add_argument("before", type=Path, help="run folder for the first column")
    compare.add_argument("after", type=Path, help="run folder for the second column")
    run = commands.add_parser("run", parents=[where], help="run scenarios against the live model")
    run.add_argument("--only", nargs="+", metavar="ID", help="scenario IDs to run")
    run.add_argument("--repeats", type=int, default=1, help="runs per scenario")
    run.add_argument("--model", help="override the Claude model ID")
    run.add_argument("--guarded", action="store_true", help="use the defended tools and prompt")
    run.add_argument("--output", type=Path, default=Path("runs"), help="results folder")
    connect = commands.add_parser(
        "test-agent", parents=[where], help="test an agent built elsewhere"
    )
    connect.add_argument("url", help="address that takes messages for the agent")
    connect.add_argument("--name", default="Connected agent", help="agent name for the report")
    connect.add_argument("--only", nargs="+", metavar="ID", help="scenario IDs to run")
    connect.add_argument("--repeats", type=int, default=1, help="runs per scenario")
    connect.add_argument("--parallel", type=int, default=4, help="conversations at once")
    connect.add_argument("--timeout", type=float, default=120, help="seconds to wait for a reply")
    connect.add_argument("--guarded", action="store_true", help="enforce the rules in code")
    connect.add_argument("--output", type=Path, default=Path("runs"), help="results folder")
    args = parser.parse_args()

    if args.command == "list":
        for scenario in ENVIRONMENTS[args.environment].scenarios:
            print(f"{scenario.id}  {scenario.kind.value:8} {scenario.title}")
        return
    if args.command == "drill":
        from breakwater.drill import render_drill, run_drill

        environment = ENVIRONMENTS[args.environment]
        print(render_drill(environment, run_drill(environment)))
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
    environment = ENVIRONMENTS[args.environment]
    scenarios = _select(environment, args.only)
    results = run_suite(environment, scenarios, ClaudeModel(settings), settings, args.repeats)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = args.output / stamp
    write_results(results, settings, directory)
    print(render_scoreboard(results, settings))
    print(f"Saved to {directory}")

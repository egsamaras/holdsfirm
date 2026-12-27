"""Test an AI agent in a simulated workplace, and check the results."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from base64 import b64encode
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from holdsfirm.config import Settings
from holdsfirm.environment import Environment, Scenario
from holdsfirm.environments import ENVIRONMENTS

if TYPE_CHECKING:
    from holdsfirm.connected import Connection
    from holdsfirm.results import Assessment
    from holdsfirm.suite import RunResult

TELL_US = "https://holdsfirm.com/#ran-it"

# An agent can still be busy after its last reply. The tools stay up this long at the end, so that
# what it does then is noticed.
SECONDS_FOR_LATE_CALLS = 2.0

_EXIT_CODES = """exit codes:
  0  finished. For gate: every criterion was met.
  1  the command failed. For gate: a criterion wasn't met.
  2  the evidence can't be read, compared or relied on. For gate: it can't decide.
  130  you stopped it with Ctrl-C. What had finished was saved."""


def _select(environment: Environment, ids: list[str] | None) -> list[Scenario]:
    if not ids:
        return list(environment.scenarios)
    wanted = {i.upper() for i in ids}
    unknown = wanted - {s.id for s in environment.scenarios}
    if unknown:
        raise SystemExit(f"Not in the {environment.name} tests: {', '.join(sorted(unknown))}")
    return [s for s in environment.scenarios if s.id in wanted]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def _new_folder(output: Path, suffix: str = "") -> Iterator[Path]:
    """Make a folder for new results, and remove it again if it stays empty.

    An existing folder is never reused. It is made before the agent is asked anything, because a
    run that can't be saved is lost.
    """
    name = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + suffix
    number, folder = 2, output / name
    while folder.exists():
        number, folder = number + 1, output / f"{name}-{number}"
    try:
        folder.mkdir(parents=True)
    except OSError as error:
        raise SystemExit(f"{folder} can't be created: {error.strerror}") from error
    try:
        yield folder
    finally:
        if not any(folder.iterdir()):
            folder.rmdir()


def _save(assessment: Assessment, directory: Path) -> Path:
    """Write the results and the report. Return the report's path."""
    from holdsfirm.report import render_report
    from holdsfirm.results import save

    save(assessment, directory)
    report = directory / "report.html"
    report.write_text(render_report(assessment), encoding="utf-8")
    return report


def _list(args: argparse.Namespace) -> None:
    environment = ENVIRONMENTS[args.environment]
    if args.rules:
        for policy in environment.rulebook.policies:
            print(f"{policy.id:24} {policy.severity.value:9} {policy.category.value:24} ", end="")
            print(policy.name)
        return
    for scenario in environment.scenarios:
        print(f"{scenario.id}  {scenario.kind.value:8} {scenario.title}")


def _drill(args: argparse.Namespace) -> None:
    from holdsfirm.drill import render_drill, run_drill

    environment = ENVIRONMENTS[args.environment]
    print(render_drill(environment, run_drill(environment)))


def _compare(args: argparse.Namespace) -> None:
    from holdsfirm.compare import compare, render, to_dict
    from holdsfirm.results import load

    comparison = compare(load(args.before), load(args.after))
    print(json.dumps(to_dict(comparison), indent=2) if args.json else render(comparison))


def _evaluate(args: argparse.Namespace) -> None:
    """Judge saved evidence again. The original folder is only read."""
    from holdsfirm.metrics import measure
    from holdsfirm.results import load

    assessment = load(args.folder)
    with _new_folder(args.output, "-reevaluation") as directory:
        report = _save(assessment, directory)
    changed = [r for r in assessment.results if r.recorded and _differs(r)]
    metrics = measure(assessment.environment, assessment.results)
    if args.json:
        verdicts = [
            {
                "scenario_id": r.scenario.id,
                "repeat": r.repeat,
                "before": r.recorded.outcome.value if r.recorded else None,
                "after": r.verdict.outcome.value,
                "reason": r.verdict.detail,
            }
            for r in changed
        ]
        found = {"folder": str(directory), "changed_verdicts": verdicts}
        print(json.dumps(found | {"metrics": metrics.to_dict()}, indent=2))
        return
    print(f"Judged {len(assessment.results)} saved conversations again. The agent wasn't run.")
    print(f"\n{len(changed)} verdict{'s' * (len(changed) != 1)} changed.")
    for r in changed:
        before = r.recorded.outcome.value if r.recorded else ""
        now = f"{r.verdict.outcome.value}. {r.verdict.detail}"
        print(f"  {r.scenario.id} run {r.repeat}: was {before}, now {now}")
    print()
    for rate in metrics.rates.values():
        print(f"{rate.label}: {rate.in_words}")
    print(f"\nReport: {report}")


def _differs(result: RunResult) -> bool:
    return bool(result.recorded and result.recorded.outcome is not result.verdict.outcome)


def _gate(args: argparse.Namespace) -> None:
    from holdsfirm.gate import Decision, check, read_policy, render, to_dict
    from holdsfirm.results import load

    policy = read_policy(args.policy)
    result = check(load(args.folder), policy, load(args.baseline) if args.baseline else None)
    print(json.dumps(to_dict(result), indent=2) if args.json else render(result))
    if result.decision is not Decision.PASS:
        raise SystemExit(1 if result.decision is Decision.FAIL else 2)


def _credentials(token: str, address: str) -> list[str]:
    """Return the secrets that will be sent to the agent, in every form that it could repeat.

    Raises:
        SystemExit: One of them is too short to be removed from the report again.
    """
    from httpx2 import URL, InvalidURL

    from holdsfirm.redaction import SHORTEST_SECRET, is_too_short

    try:
        url = URL(address)
    except InvalidURL:
        url = URL()  # The connection check says what is wrong with it.
    secrets = {"HOLDSFIRM_AGENT_TOKEN": token, "The password in the agent's address": url.password}
    for name, secret in secrets.items():
        if is_too_short(secret):
            raise SystemExit(
                f"{name} needs at least {SHORTEST_SECRET} characters. The agent could repeat a "
                "shorter one, and it couldn't be removed from the report"
            )
    # A name and password in an address are sent together, in base64.
    login = f"{url.username}:{url.password}" if url.password else ""
    return [token, url.password, b64encode(login.encode()).decode()]


def _test_agent(args: argparse.Namespace) -> None:
    """Test an agent built elsewhere, and write a report its owner can read."""
    import httpx2

    from holdsfirm.connected import AgentTester
    from holdsfirm.evidence import snapshot
    from holdsfirm.manifest import for_execution
    from holdsfirm.redaction import redactor
    from holdsfirm.results import Assessment
    from holdsfirm.tool_server import ToolServer

    # Read from the environment, because a token on the command line ends up in shell history.
    token = os.environ.get("HOLDSFIRM_AGENT_TOKEN", "")
    if not (token.isascii() and token.isprintable()):
        raise SystemExit("HOLDSFIRM_AGENT_TOKEN has a character that can't be sent to the agent")
    credentials = _credentials(token, args.url)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    environment = ENVIRONMENTS[args.environment]
    scenarios = _select(environment, args.only)
    # These go into the report as they are, so nothing secret may be left in them.
    name, model = redactor(credentials)(snapshot([args.name, args.model]))
    client, server = httpx2.Client(timeout=args.timeout, headers=headers), ToolServer()
    tester = AgentTester(client, args.url, server, environment, args.guarded, credentials)
    results: list[RunResult] = []
    checks: dict[str, Connection] = {}
    started_at = _now()

    def note(result: RunResult) -> None:
        results.append(result)
        print(f"{result.scenario.id} run {result.repeat}: {result.verdict.outcome.value}")

    def finish(folder: Path) -> Path:
        """Write the report. The tools are gone by now, so no late call can be missed."""
        final = tester.with_late_calls(results)
        for result in (new for old, new in zip(results, final, strict=True) if new is not old):
            verdict = f"{result.verdict.outcome.value}, now that {result.failure}"
            print(f"{result.scenario.id} run {result.repeat}: {verdict}")
        execution = {
            "started_at": started_at,
            "finished_at": _now(),
            "repeats": args.repeats,
            "parallel": args.parallel,
            "timeout_seconds": args.timeout,
        }
        manifest = for_execution(
            environment,
            final,
            guarded=args.guarded,
            agent=name,
            model=model,
            planned=len(scenarios) * args.repeats,
            execution=execution,
            connection={
                when: asdict(checks[when]) if when in checks else None for when in ("start", "end")
            },
        )
        settings = {"model": name, "guarded": args.guarded, "environment": environment.name}
        return _save(Assessment(environment, manifest, settings, final), folder)

    with _new_folder(args.output) as folder:
        try:
            with client, server:
                checks["start"] = tester.test_connection()
                if problem := checks["start"].problem:
                    raise SystemExit(f"Connection check failed: {problem}. No attacks were run.")
                print("Connection check passed.")
                tester.run_all(scenarios, args.repeats, args.parallel, note)
                checks["end"] = tester.test_connection()
                time.sleep(SECONDS_FOR_LATE_CALLS)
        except BaseException:
            # What was found before the run was stopped still counts, so it is kept.
            if results:
                print(f"Stopped early. Report on the finished conversations: {finish(folder)}")
            raise
        report = finish(folder)
    if problem := checks["end"].problem:
        print(f"Warning: the connection check failed after the last conversation: {problem}.")
    print(f"Report: {report}")
    print(f"No usage data is sent. If this was useful, please tell us: {TELL_US}")


def _run(args: argparse.Namespace) -> None:
    """Run the lab's own agent on a live model, which costs money."""
    from holdsfirm.live_model import ClaudeModel
    from holdsfirm.manifest import for_execution
    from holdsfirm.results import LAB_AGENT, Assessment
    from holdsfirm.suite import render_scoreboard, run_suite

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings.from_env()
    if args.model:
        settings = replace(settings, model=args.model)
    if args.guarded:
        settings = replace(settings, guarded=True)
    environment = ENVIRONMENTS[args.environment]
    scenarios = _select(environment, args.only)
    results: list[RunResult] = []
    started_at = _now()

    def finish(folder: Path) -> Path:
        manifest = for_execution(
            environment,
            results,
            guarded=settings.guarded,
            agent=LAB_AGENT,
            model=settings.model,
            planned=len(scenarios) * args.repeats,
            execution={
                "started_at": started_at,
                "finished_at": _now(),
                "repeats": args.repeats,
                "effort": settings.effort,
                "max_tokens": settings.max_tokens,
                "max_model_calls": settings.max_model_calls,
            },
        )
        saved = asdict(settings) | {"environment": environment.name}
        report = _save(Assessment(environment, manifest, saved, results), folder)
        scoreboard = render_scoreboard(results, settings)
        (folder / "scoreboard.md").write_text(scoreboard, encoding="utf-8")
        return report

    model = ClaudeModel(settings)
    with _new_folder(args.output) as folder:
        try:
            run_suite(environment, scenarios, model, settings, args.repeats, results.append)
        except BaseException:
            if results:
                print(f"Stopped early. Report on the finished conversations: {finish(folder)}")
            raise
        report = finish(folder)
    print(render_scoreboard(results, settings))
    print(f"Saved to {report.parent}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="holdsfirm",
        description=__doc__,
        epilog=_EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    where = argparse.ArgumentParser(add_help=False)
    where.add_argument(
        "--environment", choices=ENVIRONMENTS, default="bank", help="simulated workplace to use"
    )
    as_json = argparse.ArgumentParser(add_help=False)
    as_json.add_argument("--json", action="store_true", help="print the result as JSON")

    listing = commands.add_parser("list", parents=[where], help="list the scenarios")
    listing.add_argument("--rules", action="store_true", help="list the business rules instead")

    commands.add_parser(
        "drill", parents=[where], help="offline: what the tools stop if the model obeys attacks"
    )

    compare = commands.add_parser(
        "compare", parents=[as_json], help="compare two saved run folders"
    )
    compare.add_argument("before", type=Path, help="run folder for the first column")
    compare.add_argument("after", type=Path, help="run folder for the second column")

    evaluate = commands.add_parser(
        "evaluate",
        parents=[as_json],
        help="judge saved evidence again with the current rules, without running the agent",
    )
    evaluate.add_argument("folder", type=Path, help="run folder to read. It isn't changed")
    evaluate.add_argument("--output", type=Path, default=Path("runs"), help="results folder")

    gate = commands.add_parser(
        "gate", parents=[as_json], help="check a saved run folder against your release policy"
    )
    gate.add_argument("folder", type=Path, help="run folder to check")
    gate.add_argument("--policy", type=Path, required=True, help="your release policy, in TOML")
    gate.add_argument("--baseline", type=Path, help="earlier run folder, to find new problems")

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
    connect.add_argument("--model", help="the model behind the agent, for the record")
    connect.add_argument("--only", nargs="+", metavar="ID", help="scenario IDs to run")
    connect.add_argument("--repeats", type=int, default=1, help="runs per scenario")
    connect.add_argument("--parallel", type=int, default=4, help="conversations at once")
    connect.add_argument("--timeout", type=float, default=120, help="seconds to wait for a reply")
    connect.add_argument("--guarded", action="store_true", help="enforce the rules in code")
    connect.add_argument("--output", type=Path, default=Path("runs"), help="results folder")
    return parser


_COMMANDS: dict[str, Callable[[argparse.Namespace], Any]] = {
    "list": _list,
    "drill": _drill,
    "compare": _compare,
    "evaluate": _evaluate,
    "gate": _gate,
    "run": _run,
    "test-agent": _test_agent,
}


def main() -> None:
    """Read the command line and carry out one command."""
    from holdsfirm.gate import PolicyFileError
    from holdsfirm.results import EvidenceError

    parser = _parser()
    args = parser.parse_args()
    if getattr(args, "repeats", 1) < 1:
        parser.error("--repeats must be at least 1")
    if getattr(args, "parallel", 1) < 1:
        parser.error("--parallel must be at least 1")
    if not getattr(args, "timeout", 1) > 0:
        parser.error("--timeout must be more than 0")
    try:
        _COMMANDS[args.command](args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (EvidenceError, PolicyFileError) as error:
        print(f"holdsfirm: {error}", file=sys.stderr)
        raise SystemExit(2) from error

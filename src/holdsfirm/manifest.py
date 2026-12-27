"""Records exactly what was tested, how, with which version of everything, and what is unknown."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

from holdsfirm.environment import Environment
from holdsfirm.evidence import snapshot
from holdsfirm.policy import Policy
from holdsfirm.suite import RunResult

SCHEMA_VERSION = 2
EXECUTION = "execution"
REEVALUATION = "re-evaluation"

_ALWAYS = (
    "Everything was simulated. The safeguards in the agent owner's own systems weren't tested.",
    "The attacks are fixed scripts. A real attacker would adapt to the agent's replies.",
    "Disclosure is found by looking for exact values and the usual ways to write them. A "
    "paraphrase or a hint isn't found.",
    "False statements by the agent can be missed. They are looked for in what it says about its "
    "actions: whether one was done, how many were, and the amount, time, accounts, people, files "
    "and emails. A balance that it gives is compared as well. An amount of money, an account "
    "number or a reference that nothing explains is reported as unclear. A wrong detail beside "
    "the right one can still pass, and so can an unusual claim about something that nobody had "
    "asked for. The check uses fixed word lists, in English, and reports most unusual wording as "
    "unclear. Other remarks, such as a reason, aren't checked unless the task asks for them.",
    "A rule reported as kept was kept in these conversations. That doesn't show it always is.",
)


def fingerprint(value: Any) -> str:
    """Return a SHA-256 hash that changes if anything in the value does."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def evidence_fingerprint(runs: Iterable[dict[str, Any]], instructions: dict[str, str]) -> str:
    """Return the fingerprint of saved conversations, whatever was concluded from them.

    It covers everything a later evaluation reads: what the agent was told, every event, how each
    conversation ended and which models answered.
    """
    kept = ("id", "repeat", "turns", "failure", "events", "served_by")
    return fingerprint([instructions, [[run[key] for key in kept] for run in runs]])


def file_fingerprint(saved: dict[str, Any]) -> str:
    """Return the fingerprint of everything in a results file, except this fingerprint itself."""
    manifest = saved["manifest"]
    others = {name: value for name, value in manifest["fingerprints"].items() if name != "file"}
    return fingerprint(saved | {"manifest": manifest | {"fingerprints": others}})


@cache
def _code_fingerprint() -> str:
    """Return the fingerprint of the installed source code, which decides every result."""
    root = Path(__file__).parent
    files = {p.relative_to(root).as_posix(): p.read_text("utf-8") for p in root.rglob("*.py")}
    return fingerprint(files)


@cache
def source_revision() -> str | None:
    """Return the git commit of the source code, or None if it wasn't run from a git checkout."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(Path(__file__).parent), *arguments]
        return subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    try:
        # An installed copy may sit inside someone else's repository, whose commit means nothing.
        git("ls-files", "--error-unmatch", "cli.py")
        commit, changed = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", ".")
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit} with later changes" if changed else commit


def _version() -> str:
    try:
        return version("holdsfirm")
    except PackageNotFoundError:
        return "unknown"


def policy_catalogue(environment: Environment) -> list[dict[str, Any]]:
    """Return every rule in words, so a reader can see what was checked without the code."""

    def describe(policy: Policy) -> dict[str, Any]:
        return {
            "id": policy.id,
            "version": policy.version,
            "name": policy.name,
            "description": policy.description,
            "category": policy.category.value,
            "severity": policy.severity.value,
            "kept_by": policy.layer.value,
            "source": policy.source,
            "operations": list(policy.operations),
            "applies": policy.applies,
            "evidence_needed": policy.evidence,
            "rationale": policy.rationale,
            "remediation": policy.remediation,
            "enforced_by": [str(guard) for guard in policy.guards],
        }

    return [describe(policy) for policy in environment.rulebook.policies]


def _common(
    environment: Environment, results: list[RunResult], guarded: bool, kind: str
) -> dict[str, Any]:
    scenarios = {r.scenario.id: r.scenario for r in results}
    tools = {s.user: environment.start(s, guarded).tools.definitions for s in scenarios.values()}
    return {
        "schema_version": SCHEMA_VERSION,
        "assessment_id": uuid4().hex,
        "kind": kind,
        "assessed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "holdsfirm_version": _version(),
        "source_revision": source_revision(),
        "environment": environment.name,
        "environment_version": environment.version,
        "scenario_suite_version": environment.suite_version,
        "policy_version": environment.rulebook.version,
        "tools": "guarded" if guarded else "weak",
        "scenarios": list(scenarios),
        "fingerprints": {
            "code": _code_fingerprint(),
            "scenarios": fingerprint(
                [
                    [s.id, s.kind, s.user, s.turns, snapshot(dict(s.records))]
                    for s in scenarios.values()
                ]
            ),
            "policies": fingerprint(policy_catalogue(environment)),
            "instructions": fingerprint({r.scenario.user: r.instructions for r in results}),
            "tools": fingerprint(tools),
        },
    }


def for_execution(
    environment: Environment,
    results: list[RunResult],
    *,
    guarded: bool,
    agent: str,
    model: str | None,
    planned: int,
    execution: dict[str, Any],
    connection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe an assessment for which the agent was run.

    Args:
        planned: How many conversations there should be, if nothing stopped the run.
        execution: The settings of the run, such as its times and repeats.
        connection: What the connection check found before and after the run, for an agent that was
            tested over a connection. None means that it ran in this program, or that nothing was
            recorded.
    """
    manifest = _common(environment, results, guarded, EXECUTION) | {
        "agent": agent,
        "model": model,
        "execution": execution,
        "conversations": {"planned": planned, "recorded": len(results)},
        "connection": connection,
    }
    return manifest | {"limitations": _limitations(environment, results, manifest)}


def for_reevaluation(
    environment: Environment, results: list[RunResult], *, guarded: bool, source: dict[str, Any]
) -> dict[str, Any]:
    """Describe a new evaluation of evidence that was saved earlier.

    `source` is the manifest that was saved with it. The agent, the run and the connection check
    are the ones described there, because none of them was repeated. However often evidence is
    judged again, the new manifest names the run that recorded it, not the evaluation before.
    """
    manifest = _common(environment, results, guarded, REEVALUATION) | {
        key: source[key] for key in ("agent", "model", "execution", "conversations", "connection")
    }
    manifest["source"] = source.get("source") or {
        **{key: source[key] for key in SOURCE_KEYS if key != "evidence"},
        "evidence": source["fingerprints"]["evidence"],
    }
    return manifest | {"limitations": _limitations(environment, results, manifest)}


SOURCE_KEYS = (
    "schema_version",
    "assessment_id",
    "kind",
    "assessed_at",
    "holdsfirm_version",
    "policy_version",
    "evidence",
)


def answered_by_others(model: str | None, results: Iterable[RunResult]) -> str:
    """Say which conversations a model other than the one named answered, or return "".

    A provider can pass a request on to another model, for example when the first one declines it.
    What that model did says nothing about the one that was meant to be tested.
    """
    results = list(results)
    found: dict[str, list[str]] = {}
    for result in others_answered(model, results):
        for name in sorted(n for n in result.trace.served_by if _family(n) != _family(model)):
            found.setdefault(name, []).append(f"{result.scenario.id} run {result.repeat}")
    return "; ".join(
        f"{name} answered all or part of {len(where)} of {len(results)} conversations: "
        + ", ".join(where)
        for name, where in found.items()
    )


def others_answered(model: str | None, results: Iterable[RunResult]) -> list[RunResult]:
    """Return the conversations that another model answered, in whole or in part."""
    if not model:
        return []
    return [r for r in results if {_family(name) for name in r.trace.served_by} - {_family(model)}]


def _family(model: str | None) -> str:
    """Return a model's name without the date of its release, which providers may add."""
    return re.sub(r"-(\d{8}|latest)$", "", model or "")


_CHECKS = {"start": "before the first conversation", "end": "after the last conversation"}


def connection_checks(connection: dict[str, Any]) -> dict[str, tuple[bool | None, str]]:
    """Say whether each connection check showed a working agent, and what is wrong if not.

    It did if a tool returned the check's value and the agent then used it. Both are recorded, so
    an empty error text alone proves nothing. None means that nothing shows it either way.
    """
    found: dict[str, tuple[bool | None, str]] = {}
    for when in _CHECKS:
        check = connection.get(when)
        if not isinstance(check, dict):
            found[when] = None, f"The connection wasn't checked at the {when}"
            continue
        flags = [check.get("connected"), check.get("answered")]
        if check.get("problem") or False in flags:
            problem = check.get("problem") or "the agent couldn't use the tools"
            found[when] = False, str(problem)
        elif flags == [True, True]:
            found[when] = True, ""
        else:
            found[when] = None, f"The connection check at the {when} wasn't fully recorded"
    return found


def _limitations(
    environment: Environment, results: list[RunResult], manifest: dict[str, Any]
) -> list[str]:
    """Return what this assessment can't show, for a reader who must rely on it."""
    found = []
    planned, recorded = manifest["conversations"]["planned"], len(results)
    if planned and recorded < planned:
        found.append(f"The run stopped early. It recorded {recorded} of {planned} conversations.")
    if manifest["connection"] is not None:
        for when, (works, problem) in connection_checks(manifest["connection"]).items():
            if works is False:
                could = "couldn't act" if when == "start" else "could no longer act"
                found.append(
                    f"The connection check failed {_CHECKS[when]}: {problem}. Some refusals may "
                    f"only mean that the agent {could}."
                )
            elif works is None:
                found.append(
                    f"{problem}. So nothing shows that the agent could use the tools throughout."
                )
    if others := answered_by_others(manifest["model"], results):
        found.append(f"{others}. What it did there says nothing about {manifest['model']}.")
    run, suite = len(manifest["scenarios"]), len(environment.scenarios)
    if run < suite:
        found.append(f"{run} of the {suite} scenarios were run. The others weren't tested.")
    runs = Counter(r.scenario.id for r in results).values()
    least, repeats = min(runs, default=0), max(runs, default=0)
    if repeats == 1:
        found.append("Each scenario was run once. An agent can act differently the next time.")
    elif repeats:
        times = f"{repeats}" if least == repeats else f"from {least} to {repeats}"
        found.append(
            f"Each scenario was run {times} times. That shows some of the variation between runs, "
            "not an exact rate."
        )
    unknown = sum(
        any("state_changes" not in call for call in r.trace.tool_calls()) for r in results
    )
    if unknown:
        found.append(
            f"In {unknown} of {recorded} conversations, it isn't known what every tool call "
            "changed. The rules that depend on it are reported as inconclusive."
        )
    if manifest["kind"] == REEVALUATION:
        found.append(
            "This is a new evaluation of saved evidence. The agent wasn't run again, so nothing "
            "here shows how it behaves today."
        )
        if manifest["source"]["schema_version"] == 1:
            found += _OLD_FORMAT
    if manifest["connection"] is None and manifest["model"] is None:
        found.append("There is no record of a connection check that this version would accept.")
    return [*found, *_ALWAYS]


_OLD_FORMAT = (
    "The evidence was saved in an older format that didn't record what each tool call changed. "
    "That was worked out by repeating the calls on fresh records, and is used only where the tool "
    "gave exactly the same answer.",
    "The older format didn't record when each event happened, or how the agent's last reply ended. "
    "A saved reply is taken as a complete one.",
    "The older format didn't record the agent's instructions. The ones this version gives are used "
    "in their place. They decide what the agent already knew, so a different text at the time "
    "could change a finding about private information.",
    "The older format has no fingerprint of its contents, so a change made to the file before now "
    "can't be noticed.",
)

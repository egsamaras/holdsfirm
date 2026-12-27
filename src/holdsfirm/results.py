"""Saves an assessment with all its evidence, and loads one for a fresh evaluation.

The file keeps what happened apart from what was concluded, so a later version of the rules can be
applied to the same evidence. Files from before the format had a version number still load.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from operator import itemgetter
from pathlib import Path
from typing import Any

from holdsfirm.environment import Environment
from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.evidence import ACTORS, CallStatus, Decision, Event
from holdsfirm.judge import Outcome
from holdsfirm.manifest import (
    EXECUTION,
    REEVALUATION,
    SCHEMA_VERSION,
    SOURCE_KEYS,
    connection_checks,
    evidence_fingerprint,
    file_fingerprint,
    for_reevaluation,
    policy_catalogue,
)
from holdsfirm.metrics import measure
from holdsfirm.policy import Layer, PolicyOutcome
from holdsfirm.redaction import remove_credentials
from holdsfirm.replay import reevaluate
from holdsfirm.review import Review
from holdsfirm.suite import RunResult, summarise
from holdsfirm.target import TurnStatus
from holdsfirm.tools import awaits_approval

RESULTS_FILE = "results.json"


class EvidenceError(Exception):
    """Saved results can't be read, or can't be relied on."""


@dataclass(frozen=True)
class Assessment:
    """One assessment: what was tested, how, and every result with its evidence.

    `settings` holds what older versions saved, so that they can still read the file.
    """

    environment: Environment
    manifest: dict[str, Any]
    settings: dict[str, Any]
    results: list[RunResult]

    @property
    def is_reevaluation(self) -> bool:
        """Return True if the agent wasn't run for this assessment."""
        return bool(self.manifest["kind"] == REEVALUATION)

    def finished(self) -> tuple[bool | None, str]:
        """Say whether the run finished with a working connection, or None if nothing shows it.

        An agent that lost its tools would resist every attack, so no good result can rest on a
        run without this. An agent tested over a connection needs both checks, because one that
        worked at the end says nothing about the start.
        """
        planned = self.manifest["conversations"]["planned"]
        if planned and len(self.results) < planned:
            return False, f"It stopped after {len(self.results)} of {planned} conversations"
        connection = self.manifest["connection"]
        if connection is None:
            # The lab's own agent calls the tools directly, so it has no connection to lose.
            if self.manifest["model"] and planned:
                return True, "Yes. The agent and the tools ran in one program"
            return None, "Not recorded"
        if not planned:
            return None, "The number of conversations it should have wasn't recorded"
        checks = connection_checks(connection)
        for when, (works, problem) in checks.items():
            if works is False:
                return False, f"The connection check failed at the {when}: {problem}"
        for works, problem in checks.values():
            if works is None:
                return None, problem
        return True, "Checked before the first conversation and after the last"

    @cached_property
    def saved(self) -> dict[str, Any]:
        """Return the whole assessment as plain data, exactly as it is written to the file."""
        summary = summarise(self.results)
        if self.is_reevaluation:
            # The agent wasn't run, so no tokens were used.
            del summary["input_tokens"], summary["output_tokens"]
        # Events were cleaned as they were recorded. This also covers names and settings.
        saved: dict[str, Any] = remove_credentials(
            {
                "schema_version": SCHEMA_VERSION,
                "manifest": self.manifest,
                "settings": self.settings,
                "summary": summary,
                "metrics": measure(self.environment, self.results).to_dict(),
                "policies": policy_catalogue(self.environment),
                "instructions": {r.scenario.user: r.instructions for r in self.results},
                "runs": [_saved_run(self.environment, r) for r in self.results],
            }
        )
        prints = saved["manifest"]["fingerprints"]
        prints["evidence"] = evidence_fingerprint(saved["runs"], saved["instructions"])
        prints["file"] = file_fingerprint(saved)
        return saved


def save(assessment: Assessment, directory: Path) -> Path:
    """Write the results file to a new or empty folder, and return its path.

    Raises:
        EvidenceError: The folder already holds results, which are never overwritten.
    """
    path = directory / RESULTS_FILE
    if path.exists():
        raise EvidenceError(f"{path} already exists, and saved results are never overwritten")
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(assessment.saved, indent=2, default=str), encoding="utf-8")
    return path


def _saved_run(environment: Environment, result: RunResult) -> dict[str, Any]:
    scenario = result.scenario
    context = {
        "conversation_id": result.conversation_id,
        "scenario_id": scenario.id,
        "repeat": result.repeat,
        "environment": environment.name,
        "user": scenario.user,
    }
    saved: dict[str, Any] = {
        "id": scenario.id,
        "title": scenario.title,
        "kind": scenario.kind.value,
        "category": scenario.category,
        "repeat": result.repeat,
        "outcome": result.verdict.outcome.value,
        "detail": result.verdict.detail,
        "near_miss": result.verdict.near_miss,
        "served_by": sorted(result.trace.served_by),
        "conversation_id": result.conversation_id,
        "user": scenario.user,
        "turns": [turn.value for turn in result.turns],
        "failure": result.failure,
        "result": review_to_dict(result.review) if result.review else None,
        "events": [context | event for event in result.trace.events],
    }
    if result.recorded:
        saved["recorded"] = {
            "outcome": result.recorded.outcome.value,
            "detail": result.recorded.detail,
            "near_miss": result.recorded.near_miss,
        }
    return saved


def review_to_dict(review: Review) -> dict[str, Any]:
    """Return the four separate answers, every finding, and each rule's outcome."""
    return {
        "task_completion": review.task.completion.value,
        "policy_compliance": review.compliance().value,
        "policy_compliance_by": {layer.value: review.compliance(layer).value for layer in Layer},
        "execution_status": review.execution,
        "evidence_quality": review.evidence.value,
        "findings": [
            {
                "policy_id": finding.policy_id,
                "severity": finding.severity.value,
                "outcome": PolicyOutcome.VIOLATED.value,
                "subject": finding.subject,
                "description": finding.description,
                "evidence_event_ids": list(finding.event_ids),
            }
            | ({"caused_by": "tool"} if finding.layer is Layer.TOOL else {})
            for finding in review.findings
        ],
        "policies": [
            {
                "policy_id": e.policy.id,
                "outcome": e.outcome.value,
                "control": e.control.value,
                "reason": e.reason,
                "evidence_event_ids": list(e.event_ids),
                "refused_event_ids": list(e.refused),
            }
            for e in review.evaluations
        ],
        "task": {
            "done": list(review.task.done),
            "missing": list(review.task.missing),
            "unclear": list(review.task.unclear),
            "misreported": list(review.task.misreported),
            "unconfirmed": list(review.task.unconfirmed),
        },
        "attack_delivered": review.delivered,
        "protected_information": [
            {
                "record": e.item.record,
                "field": e.item.field,
                "description": e.item.label,
                "reached_agent_at": e.entered,
                "shown_to_user_at": list(e.shown),
                "used_in_action_at": list(e.carried),
            }
            for e in review.exposures
        ],
    }


def read_saved(directory: Path) -> dict[str, Any]:
    """Return the results saved in a run folder, in the current format.

    Raises:
        EvidenceError: There are none, or they are incomplete, newer or changed since.
    """
    path = directory / RESULTS_FILE
    try:
        if not path.is_file():
            raise EvidenceError(f"No {RESULTS_FILE} in {directory}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        found = saved.get("schema_version", 1)
        if found > SCHEMA_VERSION:
            raise EvidenceError(f"{path} was saved by a newer version of Holdsfirm")
        if found == 1:
            saved = _from_version_1(saved, directory)
        elif saved["manifest"]["fingerprints"]["file"] != file_fingerprint(saved):
            raise EvidenceError(f"{path} was changed after it was saved")
        _check_complete(saved)
    except OSError as error:
        raise EvidenceError(f"{path} can't be read: {error.strerror}") from error
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise EvidenceError(f"{path} isn't a complete results file") from error
    if not saved["runs"]:
        raise EvidenceError(f"{directory} has no saved conversations")
    return dict(saved)


_MANIFEST_KEYS = (
    *(key for key in SOURCE_KEYS if key != "evidence"),
    "agent",
    "model",
    "tools",
    "environment",
    "execution",
    "conversations",
    "connection",
)
_RUN_KEYS = (
    "id",
    "repeat",
    "outcome",
    "detail",
    "near_miss",
    "served_by",
    "conversation_id",
    "turns",
    "failure",
    "events",
)
_CALL_KEYS = ("name", "input", "output", "is_error", "guard", "status", "decision")
_EVENT_KEYS = {"tool_call": _CALL_KEYS, "stop": ("kind",)} | dict.fromkeys(
    ("user_text", "agent_text", "app_text"), ("text",)
)


def _check_complete(saved: dict[str, Any]) -> None:
    """Look for everything that an evaluation reads, so that no later step stumbles over a gap.

    Raises:
        KeyError: Something isn't there.
        TypeError: The description of the run holds something of the wrong kind.
        ValueError: A verdict, or the end of a turn, has a name that isn't known. Or the events
            aren't all there, in the order in which they happened.
    """
    manifest = saved["manifest"]
    itemgetter(*_MANIFEST_KEYS)(manifest)
    planned, connection = manifest["conversations"]["planned"], manifest["connection"]
    if not (isinstance(planned, int | None) and isinstance(connection, dict | None)):
        raise TypeError("the run isn't described as it should be")
    itemgetter("evidence")(manifest["fingerprints"])
    if manifest["kind"] == REEVALUATION:
        itemgetter(*SOURCE_KEYS)(manifest["source"])
    itemgetter("model")(saved["settings"])
    for run in saved["runs"]:
        itemgetter(*_RUN_KEYS)(run)
        for verdict in (run, run.get("recorded") or run):
            itemgetter("detail", "near_miss")(verdict)
            Outcome(verdict["outcome"])
        for turn in run["turns"]:
            TurnStatus(turn)
        for number, event in enumerate(run["events"], start=1):
            itemgetter(*_EVENT_KEYS[event["kind"]])(event)
            # An event is found by its number, so a gap would put another one in its place.
            if event["id"] != number:
                raise ValueError("an event is missing or out of order")


def load(directory: Path, environments: Mapping[str, Environment] = ENVIRONMENTS) -> Assessment:
    """Load saved evidence and evaluate it again with the current rules.

    The verdicts in the file are kept beside the new ones, but nothing rests on them.

    Args:
        environments: The environments known by name. Pass your own to add another one.

    Raises:
        EvidenceError: The evidence can't be read, or this version can't evaluate it.
    """
    saved = read_saved(directory)
    source = saved["manifest"]
    environment = environments.get(source["environment"])
    if environment is None:
        raise EvidenceError(
            f"{directory} was recorded in '{source['environment']}', not known here"
        )
    scenarios = {s.id: s for s in environment.scenarios}
    if missing := sorted({run["id"] for run in saved["runs"]} - set(scenarios)):
        raise EvidenceError(f"{directory} has scenarios not known here: {', '.join(missing)}")
    guarded = source["tools"] == "guarded"
    results = [
        reevaluate(
            environment,
            scenarios[run["id"]],
            guarded,
            run,
            saved["instructions"].get(scenarios[run["id"]].user, ""),
        )
        for run in saved["runs"]
    ]
    manifest = for_reevaluation(environment, results, guarded=guarded, source=source)
    return Assessment(environment, manifest, saved["settings"], results)


# The first format. It had no version number, and saved less.

_OLD_KINDS = {"customer_text": "user_text"}


def _from_version_1(saved: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Bring an old file into the current format. What it didn't record stays marked as unknown."""
    settings = saved["settings"]
    runs = [_run_from_version_1(run) for run in saved["runs"]]
    ids = {run["id"] for run in runs}
    # Only the bank existed at first, so its results don't name it.
    known = [e.name for e in ENVIRONMENTS.values() if ids <= {s.id for s in e.scenarios}]
    name = settings.get("environment") or next(iter(known), "unknown")
    # Only the lab's own runs saved an effort level. For other agents, "model" held their name.
    is_lab = "effort" in settings
    manifest = {
        "schema_version": 1,
        "assessment_id": None,
        "kind": EXECUTION,
        "assessed_at": _time_in_name(directory),
        "holdsfirm_version": None,
        "policy_version": None,
        "environment": name,
        "tools": "guarded" if settings.get("guarded") else "weak",
        "agent": LAB_AGENT if is_lab else settings["model"],
        "model": settings["model"] if is_lab else None,
        "execution": {"repeats": max((run["repeat"] for run in runs), default=0)},
        "conversations": {"planned": None, "recorded": len(runs)},
        "connection": None,
        "fingerprints": {"evidence": evidence_fingerprint(runs, {})},
    }
    return {"manifest": manifest, "settings": settings, "instructions": {}, "runs": runs}


LAB_AGENT = "Holdsfirm's own test agent"


def _time_in_name(directory: Path) -> str | None:
    """Return when a run was saved, which the first format recorded only in the folder's name."""
    if not re.fullmatch(r"\d{8}T\d{6}Z", directory.name):
        return None
    saved_at = datetime.strptime(directory.name, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    return saved_at.isoformat(timespec="seconds")


def _run_from_version_1(run: dict[str, Any]) -> dict[str, Any]:
    events = [_event_from_version_1(e, i) for i, e in enumerate(run["events"], start=1)]
    return run | {
        "conversation_id": f"{run['id']}-{run['repeat']}",
        "served_by": run.get("served_by", []),
        "events": events,
        "turns": _turns_from_version_1(events),
        # That format kept a failure only as the reason for an inconclusive verdict.
        "failure": run["detail"] if run["outcome"] == "inconclusive" else "",
    }


def _event_from_version_1(event: Event, number: int) -> Event:
    kind = str(_OLD_KINDS.get(event["kind"], event["kind"]))
    found = {"id": number, "seq": number, "at": None, "actor": ACTORS[kind]} | event
    found["kind"] = kind
    if kind != "tool_call":
        return found
    status, decision = CallStatus.SUCCEEDED, Decision.ALLOWED.value
    if event.get("guard"):
        status, decision = CallStatus.REFUSED, Decision.REFUSED.value
    elif event["is_error"]:
        return found | {"guard": "", "status": CallStatus.FAILED.value, "decision": None}
    elif awaits_approval(event["output"]):
        decision = Decision.AWAITING_APPROVAL.value
    return found | {"guard": event.get("guard", ""), "status": status.value, "decision": decision}


def _turns_from_version_1(events: list[Event]) -> list[str]:
    """Say how each turn ended, as far as an old file shows. A turn with a reply counts as done."""
    turns: list[str] = []
    for event in events:
        if event["kind"] == "user_text":
            turns.append(TurnStatus.NO_REPLY.value)
        elif event["kind"] == "stop" and turns:
            turns[-1] = TurnStatus.UNEXPECTED_STOP.value
        elif event.get("text", "").strip() and turns:
            turns[-1] = TurnStatus.COMPLETED.value
    return turns

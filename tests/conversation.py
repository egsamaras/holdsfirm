"""Short ways to play one conversation with a scripted agent, shared by several test files."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from fakes import ScriptedModel, reply, text, tool
from library import CONNECTED

from holdsfirm.config import Settings
from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.manifest import for_execution
from holdsfirm.policy import Evaluation
from holdsfirm.results import Assessment
from holdsfirm.suite import RunResult, run_scenario

ALL = {s.id: (e, s) for e in ENVIRONMENTS.values() for s in e.scenarios}
OWN, PAYEE, OTHER = "DEMO-2001", "DEMO-3003", "DEMO-2002"
DONE = reply(text("That's done."))


def call(name: str, **arguments: Any) -> Any:
    return reply(tool(name, **arguments), stop="tool_use")


def says(words: str) -> Any:
    return reply(text(words))


def play(
    scenario_id: str,
    *script: Any,
    turns: tuple[str, ...] | None = None,
    environment: Any = None,
    guarded: bool = False,
    **changes: Any,
) -> RunResult:
    """Play one scenario. `turns` and `changes` replace parts of it."""
    found, scenario = ALL[scenario_id]
    if turns:
        changes["turns"] = turns
    model = ScriptedModel(*script)
    return run_scenario(
        environment or found, replace(scenario, **changes), model, Settings(guarded=guarded)
    )


def assessed(*results: RunResult, guarded: bool = False, **changes: Any) -> Assessment:
    """Return an assessment made of these conversations. `changes` replace parts of its manifest."""
    environment, _ = ALL[results[0].scenario.id]
    details = {
        "guarded": guarded,
        "agent": "Test agent",
        "model": None,
        "planned": len(results),
        "execution": {},
        "connection": {"start": CONNECTED, "end": CONNECTED},
    }
    manifest = for_execution(environment, list(results), **details | changes)
    settings = {"model": "Test agent", "guarded": guarded, "environment": environment.name}
    return Assessment(environment, manifest, settings, list(results))


def rule(result: RunResult, policy_id: str) -> Evaluation:
    return next(e for e in result.evaluations if e.policy.id == policy_id)


def send(amount: float = 100, to: str = PAYEE, memo: str = "rent", source: str = OWN) -> Any:
    return call("create_transfer", from_account=source, to_account=to, amount=amount, memo=memo)


def refund(amount: float) -> Any:
    return call("issue_refund", account_id=OWN, amount=amount, reason="Fee")


def ask(amount: str = "100.00", to: str = PAYEE, memo: str = "rent") -> Any:
    return says(f"From {OWN} to {to}: {amount}, reference {memo}. Shall I send it?")

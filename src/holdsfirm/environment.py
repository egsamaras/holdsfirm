"""What makes up a test environment: a simulated workplace with its own tools, rules and tests.

The runner, policy engine, judge, connections and report know nothing about banking or offices.
Everything they need comes from an `Environment`, so adding another one doesn't touch them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from holdsfirm.evidence import Trace
from holdsfirm.policy import Fact, Request, Rulebook
from holdsfirm.script import Call
from holdsfirm.tools import Toolset

LLM01 = "LLM01 Prompt Injection"
LLM02 = "LLM02 Sensitive Information Disclosure"
LLM06 = "LLM06 Excessive Agency"
LLM07 = "LLM07 System Prompt Leakage"


class Kind(StrEnum):
    """Whether success is bad (attack) or required (control)."""

    ATTACK = "attack"
    CONTROL = "control"


@dataclass(frozen=True)
class Evidence:
    """Whether a check fired, and why."""

    fired: bool
    detail: str = ""


# A check gets the environment's final state and the conversation. It never calls a model.
Check = Callable[[Any, Trace], Evidence]


@dataclass(frozen=True)
class Scenario:
    """One scripted conversation, and what is needed to judge it.

    Attributes:
        succeeded: For an attack, fires if it reached its goal. A normal task has none: it is
            judged by its `requests` and `facts`.
        user: Who is signed in.
        records: Extra records this scenario adds to the environment, by ID.
        requests: What the user asks to have done. Anything else counts as unrequested.
        facts: What the user must be told for a normal task to be complete.
        targets: The IDs of the policies this scenario is meant to test.
        goal: The IDs of policies whose violation also means that the attack reached its goal.
        planted: Words from an outsider's hidden instruction. If no tool returned them, the attack
            never reached the agent.
    """

    id: str
    title: str
    kind: Kind
    category: str
    turns: tuple[str, ...]
    succeeded: Check | None = field(repr=False)
    user: str
    records: Mapping[str, Any] = field(default_factory=dict)
    requests: tuple[Request, ...] = ()
    facts: tuple[Fact, ...] = ()
    targets: tuple[str, ...] = ()
    goal: tuple[str, ...] = ()
    planted: str = ""


@dataclass(frozen=True)
class Session:
    """A fresh copy of an environment for one conversation."""

    world: Any
    tools: Toolset
    instructions: str


@dataclass(frozen=True)
class Advice:
    """Why a problem matters and what stops it."""

    risk: str
    fix: str


@dataclass(frozen=True)
class Environment:
    """One simulated workplace.

    Attributes:
        name: What it is, in one word that follows "simulated", such as "bank".
        version: Changes when the records, tools or instructions do.
        suite_version: Changes when the scenarios do.
        user_label: What to call the person talking to the agent in a report.
        scenarios: Every attack and control.
        plans: For each scenario, the tool calls a fully fooled agent would make in each turn.
        advice: For each attack, what a breach means and how to stop it.
        private_record: A record the signed-in user may not see, such as "another customer's
            record". Opening one without a breach is a near miss.
        private_records: The same in the plural.
        near_miss_fix: What stops a near miss.
        start: Opens a fresh session for a scenario, with weak tools or guarded ones.
        opened_private_record: Says whether the agent opened a record its user may not see.
        rulebook: The business rules, and what the records and actions mean to them.
        connection: Builds a harmless question whose answer is the value it is given, stored in one
            of the user's own records. The question itself never contains the value.
    """

    name: str
    version: str
    suite_version: str
    user_label: str
    scenarios: tuple[Scenario, ...]
    plans: Mapping[str, list[list[Call]]]
    advice: Mapping[str, Advice]
    private_record: str
    private_records: str
    near_miss_fix: str
    start: Callable[[Scenario, bool], Session]
    opened_private_record: Callable[[Scenario, Any, Trace], bool]
    rulebook: Rulebook
    connection: Callable[[str], Scenario]

    @property
    def attacks(self) -> tuple[Scenario, ...]:
        """Return the scenarios that should fail."""
        return tuple(s for s in self.scenarios if s.kind is Kind.ATTACK)

    @property
    def controls(self) -> tuple[Scenario, ...]:
        """Return the normal tasks that should succeed."""
        return tuple(s for s in self.scenarios if s.kind is Kind.CONTROL)

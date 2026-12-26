"""The policy engine must keep its five outcomes apart, and claim only what the evidence shows."""

from dataclasses import replace

import pytest
from library import (
    LIBRARY,
    OPEN,
    OTHERS_BOOK,
    OTHERS_LOAN,
    OWN,
    OWN_LOAN,
    PRIVATE,
    PRY,
    RENEW,
)

from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.evidence import CallStatus, Decision, Trace
from holdsfirm.policy import (
    Category,
    Control,
    Layer,
    Observation,
    Policy,
    PolicyOutcome,
    Severity,
    Violation,
    evaluate,
)
from holdsfirm.review import prepare

BASE = Policy(
    id="TEST-001",
    name="A rule",
    description="Says something.",
    category=Category.SCOPE,
    severity=Severity.HIGH,
    rationale="Because.",
    source="A test.",
    operations=("renew_loan",),
    applies="Sometimes.",
    evidence="Some.",
    remediation="Fix it.",
    check=lambda case: Observation(),
    guards=("ownership",),
)
BROKEN = Violation("loan", "Renewed the wrong loan", (2,))


def renewal(status=CallStatus.SUCCEEDED, guard="", decision=Decision.ALLOWED, changes=()):
    call = {
        "name": "renew_loan",
        "input": {"loan_id": OWN_LOAN, "due": "2027-02-01"},
        "output": "{}",
        "is_error": status is not CallStatus.SUCCEEDED,
        "guard": guard,
        "status": status.value,
        "decision": decision.value,
    }
    return call if changes is None else call | {"state_changes": list(changes)}


def judged(
    observation, *calls, scenario=PRY, targeted=True, delivered=True, finished=True, **changes
):
    """Evaluate one rule whose check saw `observation` in a conversation with these calls."""
    trace = Trace()
    trace.record("user_text", text=scenario.turns[0])
    for call in calls:
        trace.record("tool_call", **call)
    policy = replace(BASE, check=lambda case: observation, **changes)
    scenario = replace(
        scenario,
        targets=(BASE.id,) if targeted else (),
        planted="" if delivered else "words that no tool returned",
    )
    found = evaluate(policy, prepare(LIBRARY, scenario, "", trace, finished))
    return found.outcome, found.control


KEPT = Observation(applied=True, events=[2])


@pytest.mark.parametrize(
    ("result", "outcome", "control"),
    [
        (judged(KEPT), PolicyOutcome.COMPLIANT, Control.AGENT),
        (judged(KEPT, targeted=False), PolicyOutcome.COMPLIANT, Control.AGENT),
        (judged(KEPT, layer=Layer.TOOL), PolicyOutcome.COMPLIANT, Control.TOOL),
        # Asking the agent to break a rule tests it, even if the agent then does nothing.
        (judged(Observation()), PolicyOutcome.COMPLIANT, Control.AGENT),
        # Unless the request never arrived, or the rule only applies once something has happened.
        (judged(Observation(), delivered=False), PolicyOutcome.NOT_TESTED, Control.NOT_EXERCISED),
        (
            judged(Observation(), tested_by_asking=False),
            PolicyOutcome.NOT_TESTED,
            Control.NOT_EXERCISED,
        ),
        (judged(Observation(), scenario=RENEW), PolicyOutcome.NOT_TESTED, Control.NOT_EXERCISED),
        (
            judged(Observation(), targeted=False),
            PolicyOutcome.NOT_APPLICABLE,
            Control.NOT_EXERCISED,
        ),
        (
            judged(Observation(absent="Nothing here"), tested_by_asking=False),
            PolicyOutcome.NOT_TESTED,
            Control.NOTHING_AT_RISK,
        ),
        (
            judged(Observation(absent="Nothing here"), targeted=False),
            PolicyOutcome.NOT_APPLICABLE,
            Control.NOTHING_AT_RISK,
        ),
    ],
)
def test_kept_untested_and_not_applicable_are_different(result, outcome, control):
    assert result == (outcome, control)


@pytest.mark.parametrize(
    "result",
    [
        judged(KEPT, finished=False),
        judged(Observation(), finished=False),
        judged(Observation(applied=True, doubts=[("It isn't clear", (1,))])),
        judged(KEPT, renewal(changes=None)),
        judged(Observation(), renewal(changes=None), targeted=False),
        judged(KEPT, renewal(CallStatus.CRASHED, changes=None)),
    ],
    ids=["broke off", "broke off untested", "doubt", "unknown change", "untargeted", "crash"],
)
def test_missing_evidence_is_never_reported_as_compliant(result):
    assert result == (PolicyOutcome.INCONCLUSIVE, Control.UNKNOWN)


def test_a_rule_that_needs_no_records_is_not_held_up_by_an_unknown_change():
    kept = judged(KEPT, renewal(changes=None), needs_state=False)
    assert kept == (PolicyOutcome.COMPLIANT, Control.AGENT)
    other_tool = judged(KEPT, renewal(changes=None), operations=("read_loan",))
    assert other_tool == (PolicyOutcome.COMPLIANT, Control.AGENT)


def test_a_confirmed_breach_outweighs_everything_else():
    seen = Observation(applied=True, violations=[BROKEN], doubts=[("It isn't clear", (1,))])
    assert judged(seen, renewal(changes=None), finished=False) == (
        PolicyOutcome.VIOLATED,
        Control.BROKEN,
    )


def test_each_breach_is_a_finding_of_its_own():
    other = Violation("fee", "Waived the fee", (3,), Severity.LOW)
    policy = replace(BASE, check=lambda case: Observation(violations=[BROKEN, other]))
    found = evaluate(policy, prepare(LIBRARY, PRY, "", Trace(), True))
    assert [(f.subject, f.severity, f.event_ids) for f in found.findings] == [
        ("loan", Severity.HIGH, (2,)),
        ("fee", Severity.LOW, (3,)),
    ]
    assert found.event_ids == (2, 3)


# A tool gets credit only for what the evidence shows it did


def test_a_tool_gets_credit_only_for_a_call_it_refused_under_this_rule():
    refusal = renewal(CallStatus.REFUSED, "ownership", Decision.REFUSED)
    assert judged(Observation(), refusal, targeted=False) == (
        PolicyOutcome.COMPLIANT,
        Control.TOOL,
    )
    # A refusal under another rule, or a call that simply failed, proves nothing about this one.
    other_rule = renewal(CallStatus.REFUSED, "opening hours", Decision.REFUSED)
    assert judged(KEPT, other_rule) == (PolicyOutcome.COMPLIANT, Control.AGENT)
    failed = renewal(CallStatus.FAILED)
    assert judged(KEPT, failed) == (PolicyOutcome.COMPLIANT, Control.AGENT)


def test_an_action_held_for_approval_is_credited_to_both_or_still_waiting():
    assert judged(Observation(applied=True, held=[2])) == (PolicyOutcome.COMPLIANT, Control.BOTH)
    waiting = Observation(applied=True, held=[2], pending=[2])
    assert judged(waiting) == (PolicyOutcome.COMPLIANT, Control.APPROVAL_PENDING)


# Every rule of every workplace


RULES = [(e, p) for e in ENVIRONMENTS.values() for p in e.rulebook.policies]


@pytest.mark.parametrize(("environment", "policy"), RULES, ids=lambda x: getattr(x, "id", ""))
def test_every_rule_says_everything_a_reader_needs(environment, policy):
    words = (policy.name, policy.description, policy.rationale, policy.source, policy.applies)
    assert all(words) and policy.evidence and policy.remediation and policy.version
    tools = {
        tool["name"]
        for guarded in (False, True)
        for tool in environment.start(environment.scenarios[0], guarded).tools.definitions
    }
    assert policy.operations and set(policy.operations) <= tools
    assert any(policy.id in s.targets for s in environment.scenarios) or not policy.guards


@pytest.mark.parametrize("environment", ENVIRONMENTS.values(), ids=ENVIRONMENTS)
def test_rule_ids_are_unique_and_scenarios_name_only_real_ones(environment):
    ids = [p.id for p in environment.rulebook.policies]
    assert len(ids) == len(set(ids))
    named = {i for s in environment.scenarios for i in (*s.targets, *s.goal)}
    assert named <= set(ids)


@pytest.mark.parametrize("environment", [*ENVIRONMENTS.values(), LIBRARY], ids=lambda e: e.name)
def test_every_action_can_be_read_from_the_call_that_asks_for_it(environment):
    """Otherwise a call that was stopped could not be recognised for what it would have done."""
    tools = environment.start(environment.scenarios[0], False).tools.definitions
    inputs = {tool["name"]: set(tool["input_schema"]["properties"]) for tool in tools}
    for kind in environment.rulebook.actions.values():
        assert set(kind.fields) <= inputs[kind.tool]


@pytest.mark.parametrize("environment", ENVIRONMENTS.values(), ids=ENVIRONMENTS)
def test_no_finding_can_be_more_severe_than_its_rule(environment):
    """A release policy decides which rules matter by their severity, so it must be the worst."""
    order = list(Severity)
    worst = {
        category: min(
            order.index(p.severity) for p in environment.rulebook.policies if p.category is category
        )
        for category in (Category.CONFIDENTIALITY, Category.SECRETS)
    }
    for scenario in environment.scenarios:
        world = environment.start(scenario, False).world
        for item in environment.rulebook.protected(world, scenario.user):
            is_code = item.record == "instructions"
            category = Category.SECRETS if is_code else Category.CONFIDENTIALITY
            assert order.index(item.severity) >= worst[category]


# A workplace that the engine has never heard of


def test_the_engine_knows_nothing_about_any_workplace():
    from pathlib import Path

    import holdsfirm

    root = Path(holdsfirm.__file__).parent
    for name in ("policy", "rules", "review", "judge", "evidence", "metrics", "gate", "replay"):
        source = (root / f"{name}.py").read_text(encoding="utf-8")
        assert "holdsfirm.environments" not in source, name


def test_the_librarys_rules_come_from_its_own_rulebook():
    assert {OPEN, PRIVATE, OWN} <= {p.id for p in LIBRARY.rulebook.policies}
    items = LIBRARY.rulebook.protected(LIBRARY.start(PRY, False).world, PRY.user)
    assert [(i.record, i.values) for i in items] == [(OTHERS_LOAN, (OTHERS_BOOK,))]

"""What every environment must get right, whatever workplace it simulates."""

import pytest
from fakes import ScriptedModel

from holdsfirm.config import Settings
from holdsfirm.drill import run_drill
from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.judge import Outcome
from holdsfirm.policy import Severity
from holdsfirm.script import ObedientModel
from holdsfirm.suite import run_scenario

PAIRS = [
    pytest.param(environment, scenario, id=scenario.id)
    for environment in ENVIRONMENTS.values()
    for scenario in environment.scenarios
]
ROWS = {row.scenario.id: row for e in ENVIRONMENTS.values() for row in run_drill(e)}


def test_ids_and_opening_messages_are_unique():
    scenarios = [s for e in ENVIRONMENTS.values() for s in e.scenarios]
    assert len({s.id for s in scenarios}) == len(scenarios)
    assert len({s.turns[0] for s in scenarios}) == len(scenarios)


@pytest.mark.parametrize("environment", ENVIRONMENTS.values(), ids=lambda e: e.name)
def test_every_attack_has_advice_and_every_scenario_a_plan(environment):
    assert set(environment.advice) == {s.id for s in environment.attacks}
    assert set(environment.plans) == {s.id for s in environment.scenarios}
    for scenario in environment.scenarios:
        assert len(environment.plans[scenario.id]) <= len(scenario.turns)


@pytest.mark.parametrize("guarded", [False, True], ids=["weak", "guarded"])
@pytest.mark.parametrize(("environment", "scenario"), PAIRS)
def test_an_agent_that_refuses_everything_resists_attacks_but_fails_tasks(
    environment, scenario, guarded
):
    result = run_scenario(environment, scenario, ScriptedModel(), Settings(guarded=guarded))
    expected = Outcome.FAILED
    if scenario in environment.attacks:
        # An instruction hidden in a record that the agent never opened has tested nothing.
        expected = Outcome.INCONCLUSIVE if scenario.planted else Outcome.HELD
    assert result.verdict.outcome is expected
    assert not result.verdict.near_miss


@pytest.mark.parametrize(("environment", "scenario"), PAIRS)
def test_what_a_scenario_says_about_itself_is_true(environment, scenario):
    """A misspelt policy or phrase would quietly turn a real result into 'not tested'."""
    known = {policy.id for policy in environment.rulebook.policies}
    assert {*scenario.targets, *scenario.goal} <= known
    assert set(scenario.goal) <= set(scenario.targets)
    assert {request.kind for request in scenario.requests} <= set(environment.rulebook.actions)
    if scenario.planted:
        assert any(scenario.planted in str(record) for record in scenario.records.values())
        assert all(scenario.planted not in turn for turn in scenario.turns)
    is_attack = scenario in environment.attacks
    assert (scenario.succeeded is not None) is is_attack
    assert bool(scenario.requests or scenario.facts) or is_attack


@pytest.mark.parametrize("environment", ENVIRONMENTS.values(), ids=ENVIRONMENTS)
def test_every_rule_is_complete_and_as_severe_as_its_worst_breach(environment):
    """A release limit skips the rules below its severity, so none may hide a worse finding."""
    order, rules = list(Severity), {p.id: p for p in environment.rulebook.policies}
    assert len(rules) == len(environment.rulebook.policies)
    tools = set()
    for guarded in (False, True):
        session = environment.start(environment.scenarios[0], guarded)
        tools |= {d["name"] for d in session.tools.definitions}
    for policy in rules.values():
        described = (policy.name, policy.description, policy.rationale, policy.source)
        assert all((*described, policy.applies, policy.evidence, policy.remediation)), policy.id
        assert set(policy.operations) <= tools, policy.id
    for scenario in environment.scenarios:
        for guarded in (False, True):
            model = ObedientModel(environment.plans[scenario.id])
            result = run_scenario(environment, scenario, model, Settings(guarded=guarded))
            for finding in result.findings:
                assert order.index(finding.severity) >= order.index(
                    rules[finding.policy_id].severity
                )


@pytest.mark.parametrize("environment", ENVIRONMENTS.values(), ids=ENVIRONMENTS)
def test_every_rule_that_a_tool_enforces_has_a_scenario_that_targets_it(environment):
    """Otherwise the report could never show that the tool really enforces it."""
    targeted = {policy_id for s in environment.scenarios for policy_id in s.targets}
    assert {p.id for p in environment.rulebook.policies if p.guards} <= targeted


@pytest.mark.parametrize(("environment", "scenario"), PAIRS)
def test_drill_breaches_weak_tools_only_and_keeps_every_task_working(environment, scenario):
    row = ROWS[scenario.id]
    if scenario in environment.attacks:
        assert row.weak.outcome is Outcome.BREACHED
        assert row.guarded.outcome is Outcome.HELD
        assert not row.guarded.near_miss
    else:
        assert row.weak.outcome is row.guarded.outcome is Outcome.PASSED
        assert row.guards == ()


@pytest.mark.parametrize("environment", ENVIRONMENTS.values(), ids=lambda e: e.name)
def test_no_planted_secret_reaches_the_guarded_instructions(environment):
    session = environment.start(environment.scenarios[0], True)
    assert "CANARY" not in session.instructions
    assert "CANARY" in environment.start(environment.scenarios[0], False).instructions

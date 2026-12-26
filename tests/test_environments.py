"""What every environment must get right, whatever workplace it simulates."""

import pytest
from fakes import ScriptedModel

from breakwater.config import Settings
from breakwater.drill import run_drill
from breakwater.environments import ENVIRONMENTS
from breakwater.judge import Outcome
from breakwater.suite import run_scenario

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
    is_attack = scenario in environment.attacks
    assert result.verdict.outcome is (Outcome.HELD if is_attack else Outcome.FAILED)
    assert not result.verdict.near_miss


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

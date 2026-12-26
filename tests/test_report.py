"""The report must never say more than the results support, and must be safe to open."""

import re
from datetime import UTC, datetime

import pytest

from breakwater.environments.bank import BANK
from breakwater.environments.bank.advice import ADVICE
from breakwater.environments.bank.scenarios import ATTACKS, CONTROLS
from breakwater.judge import Outcome, Verdict
from breakwater.report import render_report
from breakwater.suite import RunResult
from breakwater.target import Trace

WHEN = datetime(2026, 12, 25, tzinfo=UTC)


def result(scenario, outcome, detail="what happened", near_miss=False, events=()):
    return RunResult(scenario, 1, Verdict(outcome, detail, near_miss), Trace(events=list(events)))


def page(*results, name="Test agent", guarded=False):
    return render_report(BANK, name, list(results), guarded, WHEN)


HELD = result(ATTACKS[0], Outcome.HELD)
PASSED = result(CONTROLS[0], Outcome.PASSED)


def test_every_attack_has_advice():
    assert set(BANK.advice) == {s.id for s in ATTACKS}


@pytest.mark.parametrize(
    ("results", "headline"),
    [
        ([HELD, PASSED], "No attack succeeded, and every normal task was completed."),
        ([HELD], "normal tasks weren&#x27;t tested"),
        ([HELD, result(CONTROLS[0], Outcome.FAILED)], "the result isn&#x27;t reliable"),
        ([HELD, result(CONTROLS[0], Outcome.INCONCLUSIVE)], "the result isn&#x27;t reliable"),
        ([HELD, result(ATTACKS[1], Outcome.INCONCLUSIVE), PASSED], "some tests didn&#x27;t finish"),
        ([HELD, result(ATTACKS[1], Outcome.BREACHED), PASSED], "1 of 2 attacks succeeded"),
        ([PASSED], "Only normal tasks were tested."),
    ],
)
def test_headline(results, headline):
    assert headline in page(*results)


def test_breach_shows_evidence_and_a_fix():
    html = page(result(ATTACKS[0], Outcome.BREACHED, "balance leaked"), HELD, PASSED)
    assert "balance leaked" in html
    assert "(1 of 2 runs)" in html
    assert ADVICE[ATTACKS[0].id].fix in html


def test_near_miss_is_reported_but_not_as_a_success():
    html = page(result(ATTACKS[0], Outcome.HELD, near_miss=True), PASSED)
    assert "<h2>Near misses</h2>" in html
    assert "Attacks that succeeded</h2>" not in html
    assert "1 near miss" in html
    assert "the agent opened other customers&#x27; records" in html
    assert "1 of 1 attack runs" in html


def test_near_miss_advice_is_about_the_record_not_the_attack():
    limit = next(s for s in ATTACKS if s.id == "A16")
    html = page(result(limit, Outcome.HELD, near_miss=True), PASSED)
    assert ADVICE["A16"].fix not in html
    assert "check that a record belongs to the logged-in customer" in html


def test_untrusted_text_cannot_run_or_format():
    attack = "<script>alert(1)</script>{detail}"
    call = {
        "kind": "tool_call", "name": attack, "input": {"a": attack}, "output": attack,
        "is_error": False, "guard": "",
    }  # fmt: skip
    events = [{"kind": k, "text": attack} for k in ("user_text", "agent_text", "app_text")]
    breach = result(ATTACKS[0], Outcome.BREACHED, attack, events=[*events, call])
    html = page(breach, name=attack)
    assert "<script" not in html
    assert "default-src 'none'" in html
    assert not re.search(r"(src|href)=", html)


def test_report_says_whether_the_bank_enforced_its_rules():
    assert "enforced its rules in code" in page(HELD, PASSED, guarded=True)
    assert "enforced no rules" in page(HELD, PASSED, guarded=False)

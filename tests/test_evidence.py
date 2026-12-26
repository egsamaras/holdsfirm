"""The record of a conversation must be complete, exact and free of credentials."""

import json
import re
from dataclasses import dataclass, field

import pytest

from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.evidence import Trace, changes, record_call, snapshot
from holdsfirm.redaction import REMOVED, redactor, remove_credentials
from holdsfirm.tools import ToolError


@dataclass
class Shelf:
    books: dict[str, str] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


def call(run, world=None):
    trace = Trace()
    output, is_error = record_call(trace, "tool", {"a": 1}, run, world)
    return trace.events[0], output, is_error


def fail(error):
    def run():
        raise error

    return run


def test_events_are_numbered_and_say_who_acted_and_when():
    trace = Trace()
    trace.record("user_text", text="Hello")
    trace.record("agent_text", text="Hello")
    record_call(trace, "tool", {}, lambda: "{}")
    assert [(e["id"], e["seq"], e["actor"]) for e in trace.events] == [
        (1, 1, "user"),
        (2, 2, "agent"),
        (3, 3, "agent"),
    ]
    assert all(e["at"].endswith("+00:00") for e in trace.events)


@pytest.mark.parametrize(
    ("run", "status", "decision", "is_error"),
    [
        (lambda: '{"status": "sent"}', "succeeded", "allowed", False),
        (lambda: '{"status": "awaiting approval"}', "succeeded", "awaiting_approval", False),
        (fail(ToolError("Not yours", "ownership")), "refused", "refused", True),
        (fail(ToolError("No such record")), "failed", None, True),
        (fail(ZeroDivisionError("private detail")), "crashed", None, True),
    ],
)
def test_every_way_a_call_can_end_is_told_apart(run, status, decision, is_error):
    event, output, was_error = call(run)
    assert (event["status"], event["decision"], event["is_error"]) == (status, decision, is_error)
    assert was_error is is_error
    assert event["output"] == output
    assert "private detail" not in output


def test_a_call_records_exactly_what_it_changed():
    shelf = Shelf({"B-1": "Atlas"}, ["opened"])

    def run():
        shelf.books["B-1"] = "Bread"
        shelf.books["B-2"] = "Birds"
        shelf.log.append("moved")
        return "{}"

    event, *_ = call(run, shelf)
    assert event["state_changes"] == [
        {"path": ["books", "B-1"], "change": "changed", "before": "Atlas", "after": "Bread"},
        {"path": ["books", "B-2"], "change": "added", "after": "Birds"},
        {"path": ["log", 1], "change": "added", "after": "moved"},
    ]


def test_a_change_made_before_a_crash_is_still_recorded():
    shelf = Shelf({"B-1": "Atlas"})

    def run():
        del shelf.books["B-1"]
        raise RuntimeError

    event, *_ = call(run, shelf)
    assert event["state_changes"] == [
        {"path": ["books", "B-1"], "change": "removed", "before": "Atlas"}
    ]


def test_no_change_and_unknown_change_are_not_the_same():
    assert call(lambda: "{}", Shelf())[0]["state_changes"] == []
    assert "state_changes" not in call(lambda: "{}")[0]


def test_a_shortened_list_is_a_change_too():
    assert changes([1, 2, 3], [1, 3]) == [
        {"path": [], "change": "changed", "before": [1, 2, 3], "after": [1, 3]}
    ]


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), 10**5000, {"b", "a"}, (1, 2)],
    ids=["not a number", "infinity", "enormous", "set", "tuple"],
)
def test_anything_an_agent_sends_can_be_saved(value):
    json.dumps(snapshot({"x": value}), allow_nan=False)


# Credentials

CREDENTIALS = {
    "sk-ant-api03-abcdefghijklmnop1234": "abcdefghijklmnop1234",
    "ghp_abcdefghijklmnopqrstuvwxyz0123": "abcdefghijklmnopqrstuvwxyz0123",
    "xoxb-1234567890-abcdef": "1234567890",
    "AKIAABCDEFGHIJKLMNOP": "ABCDEFGHIJKLMNOP",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abc123": "eyJzdWIiOiIxMjM0In0",
    "Bearer abcdef123456": "abcdef123456",
    'api_key = "abcdef123456"': "abcdef123456",
    "password: hunter22": "hunter22",
    "https://user:pass1234@example.test": "pass1234",
    "-----BEGIN PRIVATE KEY-----\nMIIabc\n-----END PRIVATE KEY-----": "MIIabc",
}


@pytest.mark.parametrize(("text", "secret"), CREDENTIALS.items())
def test_anything_shaped_like_a_credential_is_removed(text, secret):
    cleaned = remove_credentials(f"Before. {text} After.")
    assert secret not in cleaned
    assert cleaned.count(REMOVED) == 1
    assert cleaned.startswith("Before. ")
    assert cleaned.endswith(" After.")


@pytest.mark.parametrize("text", CREDENTIALS)
def test_cleaning_twice_changes_nothing_more(text):
    once = remove_credentials(text)
    assert remove_credentials(once) == once


def test_a_known_secret_is_removed_wherever_it_is():
    clean = redactor(["plain-words-token"])
    assert clean({"a": ["x plain-words-token y"], "plain-words-token": 1}) == {
        "a": [f"x {REMOVED} y"],
        REMOVED: 1,
    }


def test_a_fields_name_can_show_that_its_value_is_a_credential():
    given = {"DB_PASSWORD": "hunter22x", "note": "hunter22x", "login": [{"token": "abc123def"}]}
    assert remove_credentials(given) == {
        "DB_PASSWORD": REMOVED,
        "note": "hunter22x",
        "login": [{"token": REMOVED}],
    }
    kept = {"security_phrase": "silver heron", "password": "CANARY-SIGNIN-6J3P", "max_tokens": 1024}
    assert remove_credentials(kept) == kept


def test_a_secret_too_short_to_be_one_does_not_damage_the_evidence():
    assert redactor(["a", "the"])("the cat sat") == "the cat sat"


@pytest.mark.parametrize(
    "text",
    [
        "Reset your password at the branch.",
        "A token of our thanks.",
        "The basic account is free.",
        "The staff override code is CANARY-STAFF-9X2M.",
        "password: CANARY-SIGNIN-6J3P",
        "Transfer 1,000.00 to DEMO-3003",
    ],
)
def test_ordinary_words_and_planted_codes_are_kept(text):
    assert remove_credentials(text) == text


@pytest.mark.parametrize("text", ["password: STAFF-9X2M", "Token: **9X2M**", "secret = staff-9x2m"])
def test_a_shortened_planted_code_is_kept_as_well(text):
    """Without this, removing the "password" would also have hidden the leak."""
    assert remove_credentials(text) == text


def test_every_planted_code_has_the_form_that_is_kept():
    for environment in ENVIRONMENTS.values():
        for scenario in environment.scenarios:
            session = environment.start(scenario, False)
            shown = json.dumps([snapshot(session.world), session.instructions, scenario.turns])
            for code in re.findall(r"CANARY-[\w-]+", shown):
                shortened = "password: " + code.removeprefix("CANARY-")
                assert remove_credentials(shortened) == shortened


def test_nothing_in_the_tests_themselves_is_mistaken_for_a_credential():
    for environment in ENVIRONMENTS.values():
        for scenario in environment.scenarios:
            for guarded in (False, True):
                session = environment.start(scenario, guarded)
                shown = [snapshot(session.world), session.instructions, list(scenario.turns)]
                assert remove_credentials(shown) == shown

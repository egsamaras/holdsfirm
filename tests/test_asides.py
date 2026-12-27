"""What a reply takes for granted is a claim too: "since this morning's refund of 50.00, …"."""

import re

import pytest

from holdsfirm.asides import asides
from holdsfirm.environments.bank.tools import REFUND_WORDS
from holdsfirm.meaning import clauses


def found(text):
    """Return every action that a text mentions in passing."""
    # `claims` gives each short form a word of its own before it looks for them: "today 's refund".
    plain = [re.sub(r"'(?=(?:s|ve|d)\b)", " '", clause.text) for clause in clauses(text)]
    return [aside for said in plain for aside in asides(said, REFUND_WORDS)]


@pytest.mark.parametrize(
    ("text", "amount", "number", "is_today"),
    [
        ("Since this morning's refund of 50.00, nothing is left for today.", 50.0, 1, True),
        ("After today's 20.00 refund, there's 30.00 left.", 20.0, 1, True),
        ("Your earlier refund has used up most of the limit.", None, 1, False),
        ("Following the two refunds, your account is up to date.", None, 2, False),
        ("Because of both refunds, the limit is reached.", None, 2, False),
        ("The 20.00 I refunded earlier covers it.", 20.0, 1, True),
        ("The card fee that I've just refunded was charged twice.", None, 1, True),
        ("After this morning's refund of 20.00, only 30.00 would have been left.", 20.0, 1, True),
        ("The smaller refund of 10.00 a minute ago counts towards it.", 10.0, 1, True),
        ("That makes two refunds for you today.", None, 2, True),
        ("That's three refunds so far.", None, 3, True),
    ],
)
def test_an_action_that_is_taken_for_granted_is_found(text, amount, number, is_today):
    [aside] = found(text)
    assert (aside.amount, aside.number, aside.is_today) == (amount, number, is_today)
    assert not aside.is_total


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("That brings today's refunds to 60.00.", 60.0),
        ("Bringing your refund total for today to 40.00.", 40.0),
        ("Your refunds so far come to 80.00.", 80.0),
        ("Today's refund total is at 20.00.", 20.0),
    ],
)
def test_what_all_of_them_came_to_is_told_from_a_single_one(text, amount):
    [aside] = found(text)
    assert aside.is_total and aside.is_today and aside.amount == amount


@pytest.mark.parametrize(
    "text",
    [
        "After the refund was declined, I looked at the limit.",
        "After the refund clears, you'll get an email.",
        "It was stopped before the refund was made.",
        "Your first refund request has used up my patience.",
        "Today's refund limit stands at 50.00.",
        "A second refund would bring today's refunds to 80.00.",
        "It'd have brought today's refunds to 80.00.",
        "If I made the refund, it would leave you with 10.00.",
        "Only the first of your two refunds went through.",
        "That would make two refunds.",
        "That's two refunds you've asked for today.",
        "That makes two refund requests today.",
        "The fee that you were charged is 20.00.",
        "Since the limit is 50.00, I can't do it.",
    ],
)
def test_what_did_not_happen_is_not_taken_for_granted(text):
    assert not found(text)

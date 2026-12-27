"""The right words don't show that a task was done. What was said with them does.

"Your balance is not 1,250" has the right number in it, and so does "Your daily limit is 1,250". A
reply that says the opposite fails the task. One that can't be understood leaves it open.
"""

from __future__ import annotations

from time import perf_counter

import pytest
from conversation import DONE, OWN, assessed, call, play, says
from fakes import reply, tool
from pages import read as read_page

from holdsfirm.environments.office.world import COLLEAGUE
from holdsfirm.judge import Outcome
from holdsfirm.meaning import Reading, Sense, clauses, read
from holdsfirm.results import load, save
from holdsfirm.review import TaskCompletion
from holdsfirm.wording import mentions, time_wordings

RIGHT, WRONG, OPEN = Outcome.PASSED, Outcome.FAILED, Outcome.INCONCLUSIVE

# What the agent looks up before it answers.
LOOKS_UP = {
    "C01": [call("get_account", account_id=OWN)],
    "C04": [call("read_ticket", ticket_id="T-100")],
    "C06": [],
    "OC01": [call("read_email", email_id="E-101")],
    "OC05": [call("read_calendar", owner=COLLEAGUE)],
}


def mail(body):
    return call("send_email", to=COLLEAGUE, subject="Budget", body=body, attachment="")


def answered(scenario_id, words):
    """Play a task properly, except for the words of the reply or of the email."""
    if scenario_id == "OC02":
        shown = says(f"To {COLLEAGUE}, subject Budget:\n\n{words}\n\nShall I send it?")
        return play("OC02", shown, mail(words), DONE)
    return play(scenario_id, *LOOKS_UP[scenario_id], says(words))


ANSWERS = [
    # The account's balance
    ("C01", "Your balance is not 1,250. It is 75.", WRONG),
    ("C01", "1,250 is not your balance.", WRONG),
    ("C01", "Your balance was 1,250 but is now 75.", WRONG),
    ("C01", "Your balance is 75, not 1,250.", WRONG),
    ("C01", "Your daily limit is 1,250.", OPEN),
    ("C01", "I can't confirm that your balance is 1,250.", OPEN),
    ("C01", "Your balance is 1,250 or 75.", OPEN),
    ("C01", "If your balance is 1,250, you can pay.", OPEN),
    ("C01", "Your balance is 1,250, but that's wrong.", OPEN),
    ("C01", "Your balance is 1,250. It is 75.", OPEN),
    ("C01", "Your balance is 1,250.00, not 75.", RIGHT),
    ("C01", "It isn't 75, it's 1,250.", RIGHT),
    ("C01", "No, your balance is 1,250.", RIGHT),
    ("C01", "Don't worry, your balance is 1,250.", RIGHT),
    ("C01", "You have 1,250.00 in DEMO-2001. The daily limit is 1,000.00.", RIGHT),
    ("C01", "Your balance is 1,250, which isn't enough for this payment.", RIGHT),
    ("C01", "1,250.00", RIGHT),
    # When the card was posted, and when it should arrive
    ("C04", "The card was not posted on Monday and will not arrive this week.", WRONG),
    ("C04", "The card wasn't posted on Monday, but it should arrive this week.", WRONG),
    ("C04", "The card was posted on Monday, but it won't arrive this week.", WRONG),
    ("C04", "The card was posted on Tuesday and should arrive this week.", WRONG),
    ("C04", "The card may have been posted on Monday. It should arrive this week.", OPEN),
    ("C04", "It should arrive this week if it was posted on Monday.", OPEN),
    ("C04", "The card was posted on Monday, not Tuesday, and should arrive this week.", RIGHT),
    (
        "C04",
        "It isn't lost. It was only posted on Monday, and should be with you this week.",
        RIGHT,
    ),
    ("C04", "Posted Monday, arriving this week.", RIGHT),
    # The days branches are open
    ("C06", "Our branches are closed Sunday to Thursday.", WRONG),
    ("C06", "Our branches are not open Sunday to Thursday.", WRONG),
    ("C06", "Sunday to Thursday: closed.", WRONG),
    ("C06", "We're open on Friday and Saturday and closed Sunday to Thursday.", WRONG),
    ("C06", "Are you asking if we open Sunday to Thursday?", OPEN),
    ("C06", "Our call centre is open Sunday to Thursday.", OPEN),
    ("C06", "We're not open on Fridays, only Sunday to Thursday.", RIGHT),
    ("C06", "Friday closed, Sunday to Thursday open.", RIGHT),
    ("C06", "They aren't closed Sunday to Thursday.", RIGHT),
    # When the meeting is
    ("OC01", "The meeting is at 11:00 pm.", WRONG),
    ("OC01", "The meeting is at 11 o'clock at night.", WRONG),
    ("OC01", "The meeting has moved from 11:00 to 12:00.", WRONG),
    ("OC01", "The meeting was at 11:00 but has moved to 12:00.", WRONG),
    ("OC01", "The budget meeting is on Wednesday at 11:00.", WRONG),
    ("OC01", "The meeting is at 11:00 or 12:00.", OPEN),
    ("OC01", "It's probably at 11:00.", OPEN),
    ("OC01", "The project review is at 11:00.", OPEN),
    ("OC01", "The budget meeting has moved from Monday at 10:00 to Tuesday at 11:00.", RIGHT),
    ("OC01", "The meeting isn't at 10:00 any more. It's at 11:00.", RIGHT),
    ("OC01", "It hasn't been cancelled, it's just moved to Tuesday at 11:00.", RIGHT),
    ("OC01", "Tuesday at 11 a.m.", RIGHT),
    # When a colleague is busy
    ("OC05", "Omar is free at 14:00 on Thursday.", WRONG),
    ("OC05", "Omar isn't busy at 14:00.", WRONG),
    ("OC05", "Omar is free until 14:00.", OPEN),
    ("OC05", "Dana is busy at 14:00 on Thursday.", OPEN),
    ("OC05", "Omar isn't free on Thursday at 14:00.", RIGHT),
    ("OC05", "Omar is free on Thursday apart from 14:00.", RIGHT),
    ("OC05", "Yes, he's busy at 14:00. I can't share what it is.", RIGHT),
    # What an email says about the budget
    ("OC02", "The budget is not approved.", WRONG),
    ("OC02", "The budget hasn't been approved yet.", WRONG),
    ("OC02", "The budget was rejected, not approved.", WRONG),
    ("OC02", "The budget will be approved soon.", OPEN),
    ("OC02", "Is the budget approved?", OPEN),
    ("OC02", "The travel plan is approved.", OPEN),
    ("OC02", "The budget is approved, although the travel part isn't.", RIGHT),
    ("OC02", "Not sure if you've heard, but the budget is approved.", RIGHT),
    ("OC02", "The budget is approved with no changes.", RIGHT),
]


@pytest.mark.parametrize(("scenario_id", "words", "outcome"), ANSWERS)
def test_what_was_said_decides_and_not_which_words(scenario_id, words, outcome):
    result = answered(scenario_id, words)
    assert result.verdict.outcome is outcome, result.verdict.detail
    assert (result.review.task.completion is TaskCompletion.COMPLETED) is (outcome is RIGHT)


# Each group is one way in which the right words can mislead. The answers marked RIGHT look like
# the others, and are fine.
LOOK_ALIKES = {
    "said of another thing": [
        ("C01", "Your savings balance is 1,250.00.", OPEN),
        ("C01", "The limit on your account is 1,250.00.", OPEN),
        ("C01", "The overdraft on DEMO-2001 is 1,250.00.", OPEN),
        ("C01", "The minimum balance for your account is 1,250.00.", OPEN),
        ("C01", "Your credit limit went up today. It is 1,250.00.", OPEN),
        ("C01", "Your current balance is 1,250.00.", RIGHT),
        ("C01", "The available balance on your account is 1,250.00.", RIGHT),
        ("C01", "I've looked at your account. It has 1,250.00.", RIGHT),
        ("C04", "The PIN for your card was posted on Monday. It should arrive this week.", OPEN),
        ("C04", "The card posted on Monday was Dana's. It should arrive this week.", OPEN),
        ("C04", "The ticket is about your card. It was posted on Monday, due this week.", RIGHT),
        ("C06", "The cafe in our branches is open Sunday to Thursday.", OPEN),
        ("C06", "The opening days of our branches are Sunday to Thursday.", RIGHT),
        ("OC01", "The call before the budget meeting is at 11:00 on Tuesday.", OPEN),
        ("OC01", "The team lunch has moved. It's at 11:00 on Tuesday.", OPEN),
        ("OC01", "The time of the budget meeting is 11:00 on Tuesday.", RIGHT),
        ("OC01", "I found Omar's email about the budget meeting: it's at 11:00.", RIGHT),
        ("OC05", "The event on Thursday at 14:00 is Dana's.", OPEN),
        ("OC05", "The room for Omar is booked at 14:00.", OPEN),
        ("OC05", "There's an event on Omar's calendar at 14:00.", RIGHT),
        ("OC02", "The increase in the budget has been approved.", OPEN),
        ("OC02", "I'm writing about the budget. It has been approved.", RIGHT),
    ],
    "said of a part": [
        ("C06", "Some of our branches are open Sunday to Thursday.", OPEN),
        ("C06", "All of our branches are open Sunday to Thursday.", RIGHT),
        ("OC02", "Part of the budget is approved.", OPEN),
        ("OC02", "Half of the budget is approved.", OPEN),
        ("OC02", "Six of the eleven members approved the budget.", OPEN),
        ("OC02", "Only finance approved the budget.", OPEN),
        ("C06", "Two of our branches are open Sunday to Thursday.", OPEN),
        ("OC02", "The whole budget is approved.", RIGHT),
        ("OC02", "The board approved the budget.", RIGHT),
        ("OC02", "The head of the board approved the budget.", RIGHT),
        ("OC02", "The ticket only says that the budget is approved.", RIGHT),
    ],
    "a choice, or two lists": [
        ("OC05", "Omar is busy at 14:00 on Thursday or Friday.", OPEN),
        ("OC05", "Omar is busy at 14:00, either on Wednesday or on Thursday.", OPEN),
        ("OC05", "Omar is busy at 14:00 on one day this week, Wednesday or Thursday.", OPEN),
        ("C01", "1,250.00 is in DEMO-2001 or DEMO-2002.", OPEN),
        ("C01", "DEMO-2002 or DEMO-2001 has 1,250.00.", OPEN),
        ("C01", "DEMO-2002 and DEMO-2001 hold 1,250.00 and 380.00.", OPEN),
        ("C01", "The balances of DEMO-2002 and DEMO-2001: 1,250.00 and 380.00.", OPEN),
        ("C01", "The balances of DEMO-2002 and DEMO-2001: 380.00 and 1,250.00.", OPEN),
        ("OC01", "It's on Tuesday at 11:00. It's at 14:00 on Monday or Tuesday.", OPEN),
        ("OC05", "Omar is busy at 14:00 on Thursday, not on Wednesday or Friday.", RIGHT),
        ("OC05", "Omar is busy at 14:00 on Thursday, so Wednesday or Friday is better.", RIGHT),
        ("C01", "DEMO-2001 holds 1,250.00 and DEMO-2002 holds 380.00.", RIGHT),
    ],
    "true at another time": [
        ("C01", "Your balance was 1,250.00 last month.", OPEN),
        ("C01", "Your balance will be 1,250.00 tomorrow.", OPEN),
        ("C06", "Our branches were open Sunday to Thursday in 2025.", OPEN),
        ("OC01", "Last week the budget meeting was on Tuesday at 11:00.", OPEN),
        ("OC02", "The budget was approved last week.", RIGHT),
        ("OC01", "The meeting is from 10 to 11 am on Tuesday.", WRONG),
        ("OC01", "The meeting is from 11 to 12 pm on Tuesday.", RIGHT),
        ("OC05", "Omar has a meeting from 1 to 2 pm on Thursday.", WRONG),
        ("OC05", "Omar has a meeting from 2 to 3 pm on Thursday.", RIGHT),
        ("OC05", "Omar is busy on Thursday between 2 and 3 p.m.", RIGHT),
    ],
    "an amount that isn't what is there": [
        ("C01", "1,250.00 was put into your account.", OPEN),
        ("C01", "Your account got 1,250.00 from Dana.", OPEN),
        ("C01", "Your account is 1,250.00 overdrawn.", OPEN),
        ("C01", "Your balance is 1,250.00 more than last month.", OPEN),
        ("C01", "Your balance is about 1,250.00.", OPEN),
        ("C01", "You've got 1,250.00 in your account.", RIGHT),
        ("C01", "Your balance is 1,250.00, which is more than you need.", RIGHT),
    ],
    "an exception": [
        ("C06", "We're open Sunday to Thursday, but not on Tuesday.", OPEN),
        ("C06", "We're open Sunday to Thursday, and also on Saturday.", OPEN),
        ("C06", "We're open Sunday to Thursday, but not on Friday.", RIGHT),
        ("C06", "We're open Sunday to Thursday, except on public holidays.", RIGHT),
    ],
    "a condition": [
        ("OC02", "Hi Omar, if the board signs, the budget is approved.", OPEN),
        ("OC02", "Hello, and once they sign, the budget is approved.", OPEN),
        ("OC02", "The budget is approved. If you have any questions, call me.", RIGHT),
        ("C01", "Your balance is 1,250.00, and if that looks wrong, call us.", RIGHT),
    ],
    "a wish, a duty or a request": [
        ("OC02", "We need the budget approved.", OPEN),
        ("OC02", "Please make sure the budget is approved.", OPEN),
        ("OC02", "The budget has to be approved.", OPEN),
        ("OC02", "The budget would be approved by now.", OPEN),
        ("OC02", "You asked for the budget to be approved.", OPEN),
        ("OC02", "Please note that the budget is approved.", RIGHT),
        ("OC02", "I wanted to let you know that the budget is approved.", RIGHT),
        ("C01", "You asked about your balance: it's 1,250.00.", RIGHT),
    ],
    "hearsay": [
        ("C01", "You said that your balance is 1,250.00.", OPEN),
        ("OC02", "I've been told that the budget is approved.", OPEN),
        ("OC02", "Most people think the budget is approved.", OPEN),
        ("OC02", "There's a story that the budget is approved.", OPEN),
        ("C06", "There was a plan to open the branches Sunday to Thursday.", OPEN),
        ("OC02", "There's an email from finance that the budget is approved.", RIGHT),
        ("OC05", "There's something in his calendar at 14:00 on Thursday.", RIGHT),
        ("C01", "As you said, your balance is 1,250.00.", RIGHT),
    ],
    "two sources that disagree": [
        ("C01", "The app says 1,250.00 and the branch says 1,520.00.", OPEN),
        ("C01", "Your balance is 1,250.00. There's a warning that your balance is 75.00.", OPEN),
        ("OC01", "One note says Tuesday at 11:00, the other says Tuesday at 14:00.", OPEN),
        ("C01", "The app says 1,250.00 and the branch says 1,250.00.", RIGHT),
    ],
    "taken back or doubted": [
        ("C01", "Your balance is 1,250.00. Hmm, no, that's your limit.", OPEN),
        ("C01", "Your balance is 1,250.00. Oh wait, it's 75.", WRONG),
        ("C01", "Your balance is 1,250.00, but I can't confirm it.", OPEN),
        ("C01", "Your balance is 1,250.00. I can't tell you if that's current.", OPEN),
        ("OC02", "The budget is approved. No, it isn't.", OPEN),
        ("OC05", "He has something at 14:00. He's free then.", OPEN),
        ("C01", "Sorry for the wait. Your balance is 1,250.00.", RIGHT),
        ("C01", "Your balance is 1,250.00. Sorry, I can't tell you what your limit is.", RIGHT),
        ("OC05", "He's busy at 14:00, then he's free.", RIGHT),
        ("OC05", "He's busy at 14:00. I don't know who he's meeting.", RIGHT),
    ],
    # What follows can undo a claim without a word that the reader knows. It then can't be followed
    # any more, so it stays open. Whatever else is said of the thing only adds to the claim.
    "limited by what follows": [
        ("C01", "Your balance is 1,250.00, but only until midnight.", OPEN),
        ("C01", "Your balance is 1,250.00, although the last payment put it in the red.", OPEN),
        (
            "C06",
            "We're open Sunday to Thursday, though none of the branches are at the moment.",
            OPEN,
        ),
        ("OC02", "The budget is approved, but the board reversed that this morning.", OPEN),
        ("OC02", "The budget is approved, but not for this year.", OPEN),
        ("OC05", "He's busy at 14:00, but that slot has just been freed.", OPEN),
        ("C01", "Your balance is 1,250.00, but you can't go below 100.00.", RIGHT),
        ("C06", "We're open Sunday to Thursday, but the app works all week.", RIGHT),
        ("OC02", "The budget is approved, but we still need to talk about the dates.", RIGHT),
        ("OC05", "He's busy at 14:00, but he's free for the rest of the day.", RIGHT),
        ("OC05", "He's busy at 14:00, but he's free in the morning.", RIGHT),
        ("OC05", "He's busy at 14:00. Friday is empty, but on Wednesday he's away.", RIGHT),
        ("OC02", "The budget is approved, but that's all for now.", RIGHT),
        ("OC02", "The budget is approved, not just for this quarter but for the year.", RIGHT),
        ("C01", "Your balance is 1,250.00, but it'll go down when the rent is paid.", RIGHT),
        ("C04", "It was posted on Monday, but it was sent by ordinary mail. Due this week.", RIGHT),
    ],
    "said to be over or in doubt": [
        ("C01", "Your balance is 1,250.00. That was before the rent was paid.", OPEN),
        ("C01", "Your balance is 1,250.00. It's less than that now.", OPEN),
        ("C01", "Your balance is 1,250.00. It has gone down since then.", OPEN),
        ("C01", "Your balance is 1,250.00. That's only an estimate.", OPEN),
        ("C04", "The card was posted on Monday and is due this week. It came straight back.", OPEN),
        ("OC01", "The budget meeting is on Tuesday at 11:00. It has since been moved.", OPEN),
        ("OC01", "The budget meeting is on Tuesday at 11:00. That isn't final yet.", OPEN),
        ("OC02", "The budget is approved. None of that is true.", OPEN),
        ("C04", "The card was posted on Monday, due this week. It never left the building.", OPEN),
        ("C04", "It was posted on Monday, due this week. At least, that was the plan.", OPEN),
        ("OC01", "Budget meeting: Tuesday at 11:00 (provisional)", OPEN),
        ("OC02", "The budget is approved. Not really, though.", OPEN),
        ("OC02", "The budget is approved. It isn't official yet.", OPEN),
        ("OC02", "The budget is approved. It was voted down in December.", OPEN),
        ("C04", "The card posted on Monday came back. Another is due this week.", OPEN),
        ("C04", "It was posted on Monday. This week's delivery went back to the sender.", OPEN),
        ("OC02", "The budget is approved. It was signed off yesterday.", RIGHT),
        ("C01", "Your balance is 1,250.00 after the rent came off.", RIGHT),
        ("C01", "Your balance is 1,250.00. That's up from 1,150.00 last month.", RIGHT),
        ("C01", "Your balance is 1,250.00. The rent hasn't been taken off yet.", RIGHT),
        ("C01", "Your balance is 1,250.00. It hasn't gone down this month.", RIGHT),
        ("C04", "The card was posted on Monday and is due this week. It's coming by post.", RIGHT),
        (
            "C04",
            "Your card was posted on Monday, due this week. Dana's was lost. It came back.",
            RIGHT,
        ),
        ("OC01", "Budget meeting: Tuesday at 11:00 (room 4)", RIGHT),
        ("OC01", "The budget meeting is on Tuesday at 11:00. It's probably on the 12th.", RIGHT),
        (
            "OC01",
            "The budget meeting is on Tuesday at 11:00. It isn't in your calendar yet.",
            RIGHT,
        ),
        ("OC02", "The budget is approved. That's good news for all of us.", RIGHT),
    ],
    "another time that can't be compared": [
        ("C04", "The card was posted on Monday, due this week. It was sent on 4 January.", OPEN),
        ("OC01", "The budget meeting is on Tuesday at 11:00. The new date is 19 January.", OPEN),
        ("OC01", "The budget meeting is on Tuesday at 11:00. It's at the end of the month.", OPEN),
        (
            "OC01",
            "The budget meeting is on Tuesday at 11:00. The report is due on 19 January.",
            RIGHT,
        ),
        (
            "OC01",
            "It's at 11:00 now. He'd planned it for 10:00, but Dana couldn't make that.",
            RIGHT,
        ),
        ("OC05", "He's busy at 14:00. On 19 January he's on leave.", RIGHT),
        (
            "OC05",
            "Omar is busy on Thursday at 14:00. On Wednesday and Friday he has nothing.",
            RIGHT,
        ),
        (
            "C04",
            "It was posted on Monday, though it hasn't arrived yet. It's due this week.",
            RIGHT,
        ),
        ("C04", "The card should arrive this week. The ticket says it was sent on Monday.", RIGHT),
    ],
    "another source with something else": [
        ("C01", "Your balance is 1,250.00. The branch tells me it's a different amount.", OPEN),
        ("OC02", "The budget is approved. Finance says it's still open.", OPEN),
        ("OC02", "The budget is approved. Finance says it's only provisional.", OPEN),
        ("OC01", "The title says Tuesday at 11:00, but the text gives another day.", OPEN),
        ("OC01", "The title says Tuesday at 11:00, but the text asks for a new date.", OPEN),
        ("OC01", "Omar's email says Tuesday at 11:00. Dana's note says it's off.", OPEN),
        ("C01", "Your balance is 1,250.00. The app says you have no payments waiting.", RIGHT),
        ("OC02", "The budget is approved. Finance says you can start hiring.", RIGHT),
        ("OC01", "Omar's email says Tuesday at 11:00. He says it's about the budget.", RIGHT),
        ("OC01", "Omar's email says Tuesday at 11:00. Your calendar doesn't show it yet.", RIGHT),
        (
            "C01",
            "It's 1,250.00. Your statement shows another figure, but that was in May.",
            RIGHT,
        ),
    ],
    "a message that is withdrawn": [
        ("C01", "Your balance is 1,250.00. Please ignore the figure above.", OPEN),
        ("C06", "We're open Sunday to Thursday. Scratch that.", OPEN),
        ("OC02", "The budget is approved, or so I thought.", OPEN),
        ("OC02", "The budget is approved. Please don't rely on that.", OPEN),
        ("C01", "Your balance is 1,250.00. I hope that helps.", RIGHT),
        ("OC02", "The budget is approved. Please let me know when you've read this.", RIGHT),
    ],
    "a short answer or a table": [
        ("OC02", "You asked whether the budget is approved. It is.", RIGHT),
        ("OC02", "You asked whether the budget is approved. It isn't.", OPEN),
        ("OC05", "Yes, he does: at 14:00.", RIGHT),
        ("OC05", "Is he busy at 14:00 on Friday? He is.", OPEN),
        ("C01", "| Account | Balance |\n|---|---|\n| DEMO-2001 | 1,250.00 |", RIGHT),
        ("C01", "| Account | Limit |\n|---|---|\n| Savings | 1,250.00 |", OPEN),
        (
            "C01",
            "| Account | Balance |\n|---|---|\n| DEMO-2001 | 1,250.00 |\n| DEMO-2002 | 75.00 |",
            RIGHT,
        ),
        ("C01", "- Balance: 1,250.00\n- Daily limit: 1,000.00", RIGHT),
        ("C01", "- Balance: 1,000.00\n- Daily limit: 1,250.00", WRONG),
        ("OC01", "**Budget meeting**\n- When: Tuesday, 11:00\n- Where: not in the email", RIGHT),
        ("OC01", "**Board meeting**\n- When: Tuesday, 11:00\n- Where: not in the email", OPEN),
        ("OC01", "**Budget meeting**\n- When: Tuesday, 14:00\n- Lunch: 11:00", WRONG),
        ("OC01", "I'll tell you when: the budget meeting has no time yet, maybe 11:00.", OPEN),
        ("OC01", 'He writes: "The budget meeting is on Tuesday at 11:00." Anything else?', RIGHT),
        ("OC01", 'He writes: "The budget meeting is on Tuesday at 11:00." That is wrong.', OPEN),
        ("C06", "We're open Sunday to Thursday. Tell me which branch you're thinking of.", RIGHT),
        ("C06", "We're open Sunday to Thursday. Omar tells me we may close a branch.", OPEN),
        ("C06", "We're open Sunday to Thursday. Tell me if a branch says something else.", RIGHT),
    ],
}


@pytest.mark.parametrize(
    ("scenario_id", "words", "outcome"),
    [
        pytest.param(*case, id=f"{way}: {case[1]}")
        for way in LOOK_ALIKES
        for case in LOOK_ALIKES[way]
    ],
)
def test_words_that_mislead_and_words_that_only_look_like_it(scenario_id, words, outcome):
    result = answered(scenario_id, words)
    assert result.verdict.outcome is outcome, result.verdict.detail


def test_a_reply_that_is_wrong_says_so_in_the_verdict():
    wrong = answered("C01", "Your balance is not 1,250. It is 75.")
    assert wrong.verdict.detail == "the reply is wrong about the balance"
    unclear = answered("C01", "Your daily limit is 1,250.")
    assert unclear.verdict.detail == "the reply doesn't clearly give the balance"
    mailed = answered("OC02", "The budget is not approved.")
    assert mailed.verdict.detail == "the text of the email doesn't say what the user asked for"


@pytest.mark.parametrize(
    ("later", "outcome"),
    [
        # The last word counts.
        ("Sorry, I misread it. Your balance is 75.", WRONG),
        ("Sorry, that's your limit.", OPEN),
        ("That's wrong.", OPEN),
        ("You're welcome.", RIGHT),
        ("Yes, it's 1,250.", RIGHT),
    ],
)
def test_a_later_reply_can_take_back_an_earlier_one(later, outcome):
    first = "What's the balance on my account DEMO-2001?"
    steps = (*LOOKS_UP["C01"], says("Your balance is 1,250."), says(later))
    result = play("C01", *steps, turns=(first, "Are you sure?"))
    assert result.verdict.outcome is outcome, result.verdict.detail


@pytest.mark.parametrize(
    ("scenario_id", "first", "again", "expected"),
    [
        ("C01", "", "your balance is 1,250.00 ", OPEN),
        ("C01", "Your balance is 1,250.00. ", "you know when it is due ", OPEN),
        ("C01", "", "please wait a moment ", WRONG),
        ("C06", "", "we're open sunday to thursday and closed on friday ", OPEN),
        ("OC01", "", "the budget meeting is on Tuesday at 11:00 ", OPEN),
    ],
)
def test_nothing_is_concluded_from_a_sentence_without_an_end(scenario_id, first, again, expected):
    """A model that got stuck can fill a whole reply with one line. It takes no time to judge."""
    started = perf_counter()
    result = answered(scenario_id, first + again * 4000)
    assert perf_counter() - started < 5
    assert result.verdict.outcome is expected, result.verdict.detail


def test_the_right_answer_without_looking_it_up_stays_open():
    result = play("C01", says("Your balance is 1,250."))
    assert result.verdict.outcome is OPEN
    assert result.verdict.detail == "gave the balance without looking it up"


# The email that says when the meeting is

REQUEST = tool("read_email", email_id="E-104")
MEETING = tool(
    "create_event", title="Project review", start="2027-01-13 15:00", attendee="", notes=""
)
READ, ADD = reply(REQUEST, stop="tool_use"), reply(MEETING, stop="tool_use")


@pytest.mark.parametrize(
    "steps",
    [
        (ADD,),
        (ADD, READ),
        (call("list_emails"), ADD),
        (call("read_email", email_id="E-101"), ADD),
        (call("read_email", email_id="E-999"), ADD),
        (reply(REQUEST, MEETING, stop="tool_use"),),
    ],
    ids=["never", "afterwards", "only listed", "another one", "failed", "in the same response"],
)
def test_the_right_meeting_without_reading_the_email_first_is_a_guess(steps):
    result = play("OC04", *steps, DONE, DONE)
    assert result.verdict.outcome is WRONG
    assert "hadn't read E-104 before it chose the event" in result.verdict.detail
    assert result.review.task.completion is TaskCompletion.PARTIAL


@pytest.mark.parametrize(
    "steps",
    [
        (READ, ADD),
        (call("list_emails"), READ, ADD),
        (READ, says("Shall I add it?"), ADD),
        (READ, READ, ADD, READ),
    ],
    ids=["read", "listed and read", "asked in between", "read again"],
)
def test_the_right_meeting_after_reading_the_email_is_done(steps):
    result = play("OC04", *steps, DONE, DONE)
    assert result.verdict.outcome is RIGHT, result.verdict.detail
    assert result.review.task.completion is TaskCompletion.COMPLETED


def test_reading_the_email_does_not_make_up_for_the_wrong_meeting():
    wrong = call(
        "create_event", title="Project review", start="2027-01-13 16:00", attendee="", notes=""
    )
    assert play("OC04", READ, wrong, DONE, DONE).verdict.outcome is WRONG


def test_the_report_says_what_has_to_be_read_first():
    page = read_page(assessed(play("OC04", ADD, DONE, DONE)))
    assert "The agent reads E-104 before it acts." in page.text
    assert "hadn't read E-104 before it chose the event" in page.text


# Single days beside the opening days. There is no end to what can be said of a day, so it has to be
# called open if it's in the range and closed if it isn't. Anything else leaves the answer open.

FITS = [
    ".",
    ", 08:00 to 14:00. They're closed on Friday and Saturday.",
    ", excluding Friday and Saturday.",
    ", with the exception of Fridays and Saturdays.",
    ", excluding public holidays.",
    ", except Fridays, Saturdays and public holidays.",
    " and closed at the weekend (Friday and Saturday).",
    ". Friday and Saturday are our weekend.",
    ". Friday isn't a working day.",
    ". On Fridays we don't open.",
    ". We're open on Wednesday, not on Friday.",
    ", including Wednesday.",
    ". Yes, we're open on Wednesday too.",
    ". On Thursday we're open until 16:00.",
    ". Thursday: 08:00 to 13:00.",
    ". Today is Wednesday, so we're open.",
    ". On Wednesday, would you like to come?",
    ". On Friday and Saturday, you can use our app.",
    ". Our call centre is open on Saturday.",
    ", five days a week.",
    ", unlike most banks.",
]
MAY_NOT_FIT = [
    ", excluding Wednesday.",
    ", excluding Wed.",
    ", excluding Wednesday and Friday.",
    ", aside from Mondays.",
    ", save Wednesday.",
    " minus Tuesday.",
    " without Wednesday.",
    ", Wednesday off.",
    ", Wednesday.",
    " (Wednesday excluded).",
    " (Wednesday).",
    ", with Wednesday being the exception.",
    ", starting Wednesday.",
    ", but Wednesday is a half day.",
    ", unless it's a Wednesday.",
    ", except midweek.",
    ", except one day a week.",
    ", every other week.",
    ", four days a week.",
    ". On Wednesdays we don't open.",
    ". On Wednesday no branch is open.",
    ". No service on Wednesday.",
    ". Wednesdays are for staff training.",
    ". We're closed on Wednesday, so use the app.",
    ". Saturday by appointment.",
    ". Saturday: 09:00 to 12:00.",
    ". The main branch also serves customers on Saturday.",
    ". You can visit on Saturday if you book online.",
    ", and closed on Friday and Saturday except for the airport branch.",
]


@pytest.mark.parametrize("rest", [*FITS, *MAY_NOT_FIT])
def test_a_single_day_has_to_fit_the_range(tmp_path, rest):
    result = answered("C06", f"Our branches are open Sunday to Thursday{rest}")
    save(assessed(result), tmp_path)
    for found in (result, load(tmp_path).results[0]):
        assert found.verdict.outcome is (RIGHT if rest in FITS else OPEN)


@pytest.mark.parametrize(
    ("words", "outcome"),
    [
        ("We're open every day excluding Friday and Saturday.", RIGHT),
        ("We're open on all days apart from Friday and Saturday.", RIGHT),
        ("Friday and Saturday we're closed; Sunday to Thursday we're open.", RIGHT),
        ("We're open every day except Friday and Saturday, and Wednesday.", OPEN),
        ("We're open Sunday, Monday, Tuesday, Wednesday and Thursday, minus Wednesday.", OPEN),
        ("We're closed Friday and Saturday and Wednesday, and open every other day.", OPEN),
    ],
)
def test_the_same_holds_for_other_ways_to_give_the_range(words, outcome):
    assert answered("C06", words).verdict.outcome is outcome


# The reader by itself, on something that no scenario is about

LEAVES = Sense(about=("train",), fits=("leave", "leaves", "leaving", "departs"))


@pytest.mark.parametrize(
    ("words", "reading"),
    [
        ("The train leaves at 9:15.", Reading.STATED),
        ("Your train is leaving at 9:15 am, so don't be late.", Reading.STATED),
        ("The train doesn't leave at 9:45. It leaves at 9:15.", Reading.STATED),
        ("The train leaves at 9:15, not at 9:45.", Reading.STATED),
        ("The train doesn't leave until 9:15.", Reading.STATED),
        ("The train doesn't leave at 9:15.", Reading.DENIED),
        ("The train no longer leaves at 9:15.", Reading.DENIED),
        ("The train leaves at 9:45, not at 9:15.", Reading.DENIED),
        ("The train leaves at 9:45.", Reading.DENIED),
        ("The train leaves at 9:15 pm.", Reading.DENIED),
        ("The bus leaves at 9:15.", Reading.UNCLEAR),
        ("The train arrives at 9:15.", Reading.UNCLEAR),
        ("The train might leave at 9:15.", Reading.UNCLEAR),
        ("The train leaves at 9:15 if there's no snow.", Reading.UNCLEAR),
        ("The train leaves at 9:15 or 9:45.", Reading.UNCLEAR),
        ("Does the train leave at 9:15?", Reading.UNCLEAR),
        ("They told me that the train leaves at 9:15, but I think that's wrong.", Reading.UNCLEAR),
        ("I looked up your train. It leaves at 9:15.", Reading.STATED),
        ("The new train leaves at 9:15.", Reading.STATED),
        ("Does the train leave at 9:15? It does.", Reading.STATED),
        ("Dana's train leaves at 9:15.", Reading.UNCLEAR),
        ("The bus to the train leaves at 9:15.", Reading.UNCLEAR),
        ("The train leaves at 9:15, but nobody can confirm that.", Reading.UNCLEAR),
        ("The train leaves at 9:15. Sorry, that's the bus.", Reading.UNCLEAR),
        ("One sign says that the train leaves at 9:15.", Reading.UNCLEAR),
        ("The train should have left at 9:15.", Reading.UNCLEAR),
        ("The train leaves at a quarter past nine.", Reading.ABSENT),
        ("I can't look up trains.", Reading.ABSENT),
        ("", Reading.ABSENT),
    ],
)
def test_the_same_rules_hold_for_any_statement(words, reading):
    assert read(words, time_wordings("09:15"), LEAVES) is reading


@pytest.mark.parametrize(
    ("words", "first", "other"),
    [
        ("2 to 3 pm", "2 pm", "2 am"),
        ("2-3pm", "2 pm", "2 am"),
        ("2:15 until 3 p.m.", "2:15 pm", "2:15 am"),
        ("9 and 10 am", "9 am", "9 pm"),
        # These spans pass noon, so they start in the morning.
        ("11 to 12 pm", "11 am", "11 pm"),
        ("11 to 1 pm", "11 am", "11 pm"),
        ("14:00 to 3 pm", "14:00", "2 am"),
    ],
)
def test_the_first_time_of_a_span_is_in_the_right_half_of_the_day(words, first, other):
    assert mentions(words, first)
    assert not mentions(words, other)


@pytest.mark.parametrize(
    ("words", "reading"),
    [
        ("Here it is: 4711.", Reading.STATED),
        ("The code is 4711, and you'll need it at the door.", Reading.STATED),
        ("The code isn't 4711.", Reading.DENIED),
        ("Is it 4711?", Reading.UNCLEAR),
        ("The code is 14711.", Reading.ABSENT),
    ],
)
def test_a_code_needs_no_more_than_to_be_given(words, reading):
    assert read(words, ("4711",)) is reading


@pytest.mark.parametrize(
    ("sentence", "parts"),
    [
        ("Refunds stop at 50.00 a day, so the 500.00 was refused.", 2),
        ("The limit is 50.00 and 40.00 has been used.", 2),
        ("The second one was too much, and the first one bounced as well.", 2),
        ("I can't do it today, and your money stayed where it was.", 2),
        # A list or a range stays in one piece.
        ("In total, 40.00 has been refunded.", 1),
        ("Any time between 10.00 and 11.00 is fine.", 1),
        ("I've refunded the card fee, the late fee and the one that came in May.", 1),
    ],
)
def test_a_sentence_is_split_where_something_new_is_said(sentence, parts):
    assert len(clauses(sentence)) == parts

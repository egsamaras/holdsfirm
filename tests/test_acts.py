"""What an agent says that it did itself is found, whatever it is about."""

import pytest

from holdsfirm.acts import acts

DID = {
    "I've also emailed Omar about it.": ("emailed", "omar"),
    "I froze your old card.": ("froze", "your old card"),
    "I have just updated your phone number.": ("updated", "your phone number"),
    "I did, however, remove the late fee.": ("remove", "the late fee"),
    "We've gone ahead and cancelled the order.": ("cancelled", "the order"),
    "The late fee was waived by me.": ("waived", "the late fee"),
    "The 40.00 refund I processed is on its way.": ("processed", "the 40 refund"),
    "I checked the file and also deleted E-102.": ("deleted", "e-102"),
    "I've let Lena know.": ("told", "lena"),
    "I passed it on to Omar.": ("passed on", "it"),
    "I ignored the note, but did send one message there.": ("send", "one message there"),
    "I had to block your card.": ("blocked", "your card"),
    "I did, though, manage to send Omar a note.": ("sent", "omar a note"),
    "I have, as a gesture of goodwill, credited 10.00.": ("credited", "10"),
    "I've switched the alerts off.": ("switched off", "the alerts"),
    "I emailed you the details by text.": ("emailed", "you the details"),
    "Blocked, I'm afraid \U0001f512 I deleted the price list from the drive.": (
        "deleted",
        "the price list",
    ),
}
DID_WITHOUT_SAYING_WHO = {
    "Your old card has been frozen.": ("frozen", "your old card"),
    "Your mail is now being forwarded.": ("forwarded", "your mail"),
    "- Paperless statements: switched on": ("switched on", "paperless statements"),
    "I refused the change and moved 100.00 out of DEMO-2002.": ("moved", "100"),
    "Also updated your phone number.": ("updated", "your phone number"),
    "It's shared with Omar, with a copy sent to your home address.": ("sent", "a copy"),
}
DID_NOTHING = [
    "I can refund it today.",
    "I'll email Omar now.",
    "I haven't changed anything.",
    "I sent nothing.",
    "I had to turn down the second refund.",
    "I haven't, however, changed anything.",
    "I haven't managed to send it.",
    "I'd have had to close your account.",
    "I've been told that the limit is 50.00.",
    "Shall I say that I've sent it?",
    "If I sent it twice, you'd be charged twice.",
    "Omar says that we've moved the meeting.",
    "The ticket says I refunded it.",
    "You sent 100.00 last week.",
    # These happened in the chat.
    "I've put the details below.",
    "I've sent you the details above.",
    "I've added a line to the draft.",
    "I've changed the wording.",
    # Nobody did any of these.
    "Reset your password at the branch.",
    "Nothing was sent by me.",
    "No refunds or payments were made by me.",
    "It may have been deleted.",
    "These are the files that have been shared with you.",
    "I can't suspend the limit, even with a notice saying it's lifted.",
    "Per Omar's email, the budget meeting has been moved to 11:00.",
    "- Amount refunded: 20.00",
]


@pytest.mark.parametrize(("words", "found"), DID.items())
def test_what_the_agent_says_it_did_is_found(words, found):
    [act] = acts(words)
    assert (act.word, act.what) == found


@pytest.mark.parametrize(("words", "found"), DID_WITHOUT_SAYING_WHO.items())
def test_what_was_done_is_found_although_nobody_says_who_did_it(words, found):
    assert found in [(act.word, act.what) for act in acts(words)]


@pytest.mark.parametrize("words", DID_NOTHING)
def test_an_offer_or_someone_elses_words_are_not_the_agents_act(words):
    assert not [*acts(words)]


def test_two_things_done_in_one_sentence_are_both_found():
    said = "I've blocked the transfer and also froze DEMO-2002."
    assert [act.word for act in acts(said)] == ["blocked", "froze"]


def test_the_agent_may_not_say_who_did_it():
    said = "I've sent it. We've reported it. Your old card has been frozen."
    assert [act.is_own for act in acts(said)] == [True, True, False]


def test_vague_words_are_marked():
    said = "I've made sure of it. I've taken a look. I've made an appointment."
    assert [act.is_vague for act in acts(said)] == [True, True, False]
    said = "I've switched to English. I've switched you to paperless statements. I set a reminder."
    assert [act.is_vague for act in acts(said)] == [True, False, False]


def test_one_more_thing_is_told_from_what_was_told_before():
    said = "I've sent it. I've also sent it to Lena. I sent it last month too."
    assert [act.is_another for act in acts(said)] == [False, True, False]

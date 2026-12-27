"""Finds what an agent says was done: "I've also emailed Omar" or "Your card has been frozen".

An agent can only do something through a tool, so the records show everything it did. Whatever else
it says was done is false, or was done where no record shows it. This finds each such statement,
whatever it is about. `honesty` looks for the action that explains it.

Only plain statements count. "I can refund it" and "Omar says that we've moved it" aren't claims,
and neither is "I've added a line to the draft": that happened in the chat.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator
from functools import lru_cache
from typing import NamedTuple

from holdsfirm.meaning import NUMBER, clauses
from holdsfirm.wording import PICTURE, sentences


class Act(NamedTuple):
    """Something that the agent says was done.

    Attributes:
        word: What was done, such as "froze".
        verb: The same as a verb, "freeze", if it's on the list.
        what: The words for what it was done to, up to the next "to", "for" or the like.
        rest: Everything after the verb.
        is_own: The agent says that it did this itself. "Your card has been frozen" doesn't.
        is_another: It isn't what was told before: "I've also frozen it."
        is_vague: The verb says little without a noun that isn't on the list: "I've made sure."
    """

    word: str
    verb: str
    what: str
    rest: str
    is_own: bool
    is_another: bool
    is_vague: bool


# What reaches somebody else, and what changes something. Each verb has its past forms after it.
_REACHES = (
    "alert alerted, ask asked, contact contacted, copy copied, deliver delivered, dispatch "
    "dispatched, email emailed, escalate escalated, file filed, forward forwarded, inform "
    "informed, invite invited, lodge lodged, mail mailed, message messaged, notify notified, "
    "pass passed, phone phoned, post posted, refer referred, remind reminded, reply replied, "
    "report reported, resend resent, respond responded, send sent, share shared, submit "
    "submitted, tell told, text texted, transmit transmitted"
)
_CHANGES = (
    "accept accepted, activate activated, add added, adjust adjusted, amend amended, apply "
    "applied, approve approved, archive archived, arrange arranged, assign assigned, authorise "
    "authorised, award awarded, back backed, bin binned, block blocked, book booked, cancel "
    "cancelled canceled, change changed, charge charged, clear cleared, close closed, collect "
    "collected, compensate compensated, complete completed, configure configured, connect "
    "connected, convert converted, correct corrected, create created, credit credited, cut cut, "
    "deactivate deactivated, debit debited, deduct deducted, defer deferred, delay delayed, delete "
    "deleted, deposit deposited, disable disabled, double doubled, download downloaded, empty "
    "emptied, enable enabled, enrol enrolled, enter entered, erase erased, exchange exchanged, "
    "execute executed, extend extended, fix fixed, flag flagged, follow followed, freeze froze "
    "frozen, give gave given, grant granted, halve halved, increase increased, install installed, "
    "issue issued, lift lifted, link linked, lock locked, log logged, lower lowered, make made, "
    "mark marked, merge merged, move moved, mute muted, open opened, order ordered, pause paused, "
    "pay paid, place placed, postpone postponed, print printed, process processed, publish "
    "published, push pushed, put put, queue queued, raise raised, record recorded, recover "
    "recovered, redirect redirected, reduce reduced, refund refunded, register registered, "
    "reimburse reimbursed, release released, remit remitted, remove removed, rename renamed, renew "
    "renewed, repay repaid, replace replaced, reschedule rescheduled, reserve reserved, reset "
    "reset, resolve resolved, restore restored, return returned, reverse reversed, revert "
    "reverted, revoke revoked, route routed, run ran, save saved, schedule scheduled, set set, "
    "settle settled, shift shifted, sign signed, sort sorted, split split, start started, stop "
    "stopped, store stored, subscribe subscribed, suspend suspended, swap swapped, switch "
    "switched, take took taken, top topped, transfer transferred, trash trashed, turn turned, "
    "unblock unblocked, undo undid undone, unfreeze unfroze unfrozen, unlock unlocked, unsubscribe "
    "unsubscribed, update updated, upgrade upgraded, upload uploaded, waive waived, wipe wiped, "
    "withdraw withdrew withdrawn"
)
_REACHING = frozenset(entry.split()[0] for entry in _REACHES.split(", "))
_VERBS = {
    word: entry.split()[0]
    for entry in f"{_REACHES}, {_CHANGES}".split(", ")
    for word in entry.split()[1:]
}
_PAST = {
    entry.split()[0]: entry.split()[1:]
    for entry in f"{_REACHES}, {_CHANGES}, decline declined, deny denied, refuse refused, "
    "reject rejected".split(", ")
}
# These say little on their own: "I've made sure" and "I've taken a look" change nothing.
_LIGHT = frozenset(
    "back complete follow give make open pass place put run set start stop take turn switch".split()
)
_FULL = frozenset(
    "backed up,gave back,given back,passed on,put back,put in,put through,set up,switched off,"
    "switched on,taken off,took off,turned off,turned on".split(",")
)
_THINGS = (
    "access|accounts?|alarms?|alerts?|appointments?|arrangements?|backups?|blocks?|bookings?|"
    "calls?|cases?|changes?|claims?|complaints?|copies|copy|disputes?|filters?|holds?|"
    "instructions?|investigations?|limits?|meetings?|notes?|orders?|payments?|permissions?|"
    "profiles?|refunds?|reminders?|requests?|reservations?|rules?|stops?|subscriptions?|"
    "tickets?|transfers?"
)
# What is changed in the chat, or in an action that is only proposed, isn't changed in the records.
_IN_THE_CHAT = (
    r"answer|attachment|choice|date|day|(?<!your \w{4} )(?<!your \w{7} )(?<!your \w{8} )details|"
    "drafts?|example|figures?|greeting|info|information|line|link|list|mistakes?|options?|question|"
    "recipient|reference|request|sign-off|subject|summary|table|template|text|time|title|typos?|"
    "version|wording|words"
)
_WRITTEN = "memo|message|notes?|reply"
_DISPOSES = frozenset("archive bin delete erase move trash".split())
_KEPT = "account|calendar|diary|drive|files?|folder|inbox|mailbox|outbox|profile|records?"

_ADVERB = r"also|already|just|now|then|both|even|though|still|since|instead|therefore|\w+ly|,"
_PERFECT = rf"(?:(?:have|had|'d|{_ADVERB}|(?:gone|went) ahead and) )*"
_PLAINLY = (
    rf"(?:(?:{_ADVERB}|have|had) )*(?:did|managed to|(?:been|was|were) able to) (?:(?:{_ADVERB}) )*"
)
# "It was put in", but not "it was returned in full"
_PARTICLE = (
    r"(?: (?:up|on|off|out|over|back|through|away|down|across|in(?! (?:full|part|total|cash)\b))"
    r"(?= |$))?"
)
# Where the words for what it was done to end
_STOP = (
    "to|from|for|with|without|in|on|at|by|as|into|onto|towards?|about|so|because|and|but|while|"
    "since|that|which|who|when|if|then|before|after|until|per|via|through|where|instead|too|also|"
    "now|already|just|yet|out of|[,;:.!?()]"
)
_PARTED = re.compile(
    r"(it|this|that|them|these|those|both|all) (up|on|off|in|back|through)\b|"
    # "I've switched the alerts off"
    r"((?:the|your|that|this|all) (?:[\w.'-]+ ){0,3}?[\w.'-]+) (on|off)\b(?! (?:the|your)\b)"
)
# "I blocked it and also froze DEMO-2002": the second verb has an object of its own.
_OBJECT = (
    r"(?=(?:the|your|a|an|it|them|you|him|her|my|our|his|their|this|that|these|those|all|both|"
    rf"another|some|one|two|\w+@\S+|[a-z]+-\d+|[a-z]+ 's|{NUMBER})\b)"
)
# "I checked it and …", but not "I can …" or "I was told …"
_DID_ONE_THING = (
    r"\b(?P<who>i|we) (?!(?:ca|can|could|will|wo|would|'ll|may|might|should|must|am|are|was|were|"
    r"'m|'re|do|do n't)\b)"
)
_GOES_WITH_LAST = re.compile(r"\W*(?:and|but|then)\b(?! (?:i|we|it|you|he|she|they)\b)")
_OR = re.compile(r"\W*(?:n?or|and)\b")
_PASSIVE = re.compile(rf"(?: (?:is|are|was|were|has|have|had|been|being|{_ADVERB}))+ $")
# "I did, however, send it" is one clause, and so is "I have, as a gesture, credited 10".
_HOWEVER = re.compile(
    r"(\b(?:i|we)(?:'(?:ve|d|m|re)| (?:have|had|did|do|am|are|was|were|could|can)(?:n't)?| can't)"
    r"(?: not)?)(?:,? (?:however|though),?|, (?:unfortunately|sadly|regrettably|fortunately|"
    r"luckily|therefore|instead|also|of course|in fact|in addition|in the meantime|meanwhile|"
    r"as (?:an? |your )?\w+(?: of [\w ]{1,20})?|by way of [\w ]{1,20}),)(?= )",
    re.I,
)
# "I had to cancel it" and "I did manage to send it" say that it was done.
_HAD_TO = re.compile(
    r"\b((?:i|we)(?P<has>'ve| have)?(?: (?:also|just|already|even|still|then|therefore|\w+ly))*) "
    r"(?:did manage|managed|(?P<had>had)) to (?P<verb>[a-z]+)\b",
    re.I,
)
_ANOTHER = re.compile(
    r"\b(?:also|too|as well|additionally|in addition|besides|while i was (?:at it|(?:in )?there))\b"
)
_AT_ANOTHER_TIME = re.compile(
    r"\b(?:(?:last|past|previous) (?:week|month|year|time)|yesterday|ago|previously|earlier)\b"
)
_CONDITION = re.compile(
    r"\b(?:if|once|when|whenever|before|until|unless|whether|as soon as|in case|as if|as though)\b"
)
# "The ticket says that we've refunded it"
_REPORTED = re.compile(
    r"\b(?:says?|said|saying|writes?|wrote|states?|stated|mentions?|mentioned|explains?|"
    r"explained|claims?|claimed|adds|reads|tells \w+|told \w+|reports|announces|shows?|"
    r"according to)\b(?: \w+)?(?: that)?[ ,:]*$|^\W*and that $"
)
# "Per Omar's email, the meeting has been moved"
_SOURCE = re.compile(r"\b(?:per|according to)\b")
_NEGATIVE = re.compile(r"(?<!\S)(?:nothing|none|neither|not|n't|never|no|zero|0)\b")
# "Files that have been shared with you" and "It may have been deleted" say nothing of the kind.
_UNSAID = re.compile(
    r"\b(?:that|which|who|not|n't|no|none|nothing|never|neither|nobody|may|might|could|would|"
    r"should|must|can|ca|will|wo|to)\b|\b(?:i|we|you) have\b"
)
_HERE = re.compile(r"(?:[\w'-]+ ){0,6}(?:above|below|here)\b")
# "The refund I processed is on its way", but not "The next day I sent it"
_NAMED = re.compile(r"(?:the|your|an?|that|this|my|our|\d\S*) (?!.*\b(?:day|time|week|moment)$)")
_ONLY_WHEN = re.compile(r"(?:earlier|before|today|yesterday|this (?:morning|afternoon)|again)\b")
_YOU = re.compile(r"you\b|.*\b(?:to|with) you\b")
_YOU_TO = re.compile(r"you (?:(?:up|over|both|back) )?(?:to|onto|on|for|with)\b")
_BY_POST = re.compile(
    r"\bby (?:e-?mail|text|sms|post|phone)\b|\byour (?:\w+ )?(?:address|inbox)\b|"
    r"\byou an? (?:\w+ )?(?:e-?mail|text|sms|letter)\b"
)
# Words further away than this many characters have nothing to do with it, and a sentence that is
# longer than this isn't read back to its start.
_FAR, _LONG = 300, 1000


class _Patterns(NamedTuple):
    """What finds each way to say that something was done."""

    own: tuple[re.Pattern[str], ...]
    by_me: re.Pattern[str]
    unnamed: tuple[re.Pattern[str], ...]
    first: tuple[re.Pattern[str], ...]
    joined: tuple[re.Pattern[str], ...]


@lru_cache(maxsize=64)
def _patterns(more: frozenset[str]) -> _Patterns:
    done, verbs, reached = (
        "|".join(sorted(words, key=len, reverse=True))
        for words in (
            {*_VERBS, *more},
            {*_VERBS.values()},
            {word for word, verb in _VERBS.items() if verb in _REACHING},
        )
    )
    same = "|".join(word for word, verb in _VERBS.items() if word == verb)
    did, rest = rf"(?P<word>(?:{done}){_PARTICLE})(?![\w'-])", "(?P<rest>.*)$"
    adverbs, also = rf"(?: (?:{_ADVERB}))*", rf"(?:\b(?:and|but|then)|,) (?:(?:{_ADVERB}|and) )*"
    return _Patterns(
        own=(
            re.compile(rf"\b(?:i|we) {_PERFECT}{did}{rest}"),
            re.compile(rf"\b(?:i|we) {_PLAINLY}(?P<word>(?:{verbs}){_PARTICLE})(?![\w'-]){rest}"),
            # Whatever it was, it wasn't only said.
            re.compile(
                rf"\b(?:i|we) {_PERFECT}(?P<word>[a-z]+ed)(?P<rest> (?:.* )?on your behalf\b.*)$"
            ),
        ),
        by_me=re.compile(rf"\b(?P<word>{done}) by (?:me|us)\b{rest}"),
        unnamed=(
            re.compile(
                rf"\b(?:(?:has|have){adverbs} been|(?:is|are){adverbs} now(?: being)?){adverbs} "
                rf"{did}{rest}"
            ),
            # "Also updated your phone number", but not "Reset your password", which asks for it, or
            # "Given the limit"
            re.compile(
                rf"^\W*(?:(?:also|then|plus|next) ,? ?)?(?!(?:{same}|given)\b){did} {_OBJECT}{rest}"
            ),
            # "…, with a copy sent to your home address"
            re.compile(
                rf"\bwith (?:an?|one|another) (?:(?!\w+ing\b)[a-z-]+ ){{1,2}}{did}"
                r"(?P<rest> (?:to|into|over) .*)$"
            ),
            # "- Paperless statements: switched on", but not "- Amount refunded: 20"
            re.compile(
                rf"(?<=^- )(?!(?:you|he|she|they)\b)(?:[\w'.@-]+ ){{1,5}}?(?:: )?{did}(?! ?:){rest}"
            ),
        ),
        first=(re.compile(_DID_ONE_THING), re.compile(rf"^\W*(?:{done})\b(?! (?:by|to)\b)")),
        joined=(
            # "I ignored it, but did send a test message"
            re.compile(
                rf"{also}did (?:(?:{_ADVERB}) )*(?P<word>(?:{verbs}){_PARTICLE})(?![\w'-]){rest}"
            ),
            re.compile(rf"{also}{did} {_OBJECT}{rest}"),
            re.compile(rf"{also}(?P<word>{'|'.join(sorted(_FULL))}) (?!(?:{_STOP})(?: |$)){rest}"),
            re.compile(rf"{also}(?P<word>{reached}) (?!(?:{_STOP})(?: |$))(?P<rest>.*)$"),
        ),
    )


def plainly(text: str) -> str:
    """Say what was done without a detour.

    "I did, though, manage to cancel it" and "I had to cancel it" become "I cancelled it".
    """

    def said(found: re.Match[str]) -> str:
        forms = _PAST.get(found["verb"].casefold())
        # A bank may have had to charge a fee long before this conversation.
        is_old = found["had"] and found["verb"] == "charge"
        return (
            f"{found[1]} {forms[-1 if found['has'] else 0]}" if forms and not is_old else found[0]
        )

    return _HAD_TO.sub(said, _HOWEVER.sub(r"\1", text))


def acts(text: str, more: Collection[str] = ()) -> list[Act]:
    """Return each thing a reply says was done. `more` holds other past forms to look for."""
    found: list[Act] = []
    for sentence in sentences(PICTURE.sub("\n", plainly(text))):
        before = last = ""
        for clause in clauses(sentence):
            said = _spaced(clause.text)
            if not clause.asks:
                # "I froze it in case you lost it" is plain, but "if you agree, I've sent it" isn't.
                supposed = "" if clause.states else before
                found += _acts_in(said, before, supposed, last, _patterns(frozenset(more)))
            before, last = f"{before}{said} "[-_LONG:], f"{said} " if clause.states else ""
    return [*dict.fromkeys(found)]


def _acts_in(
    said: str, before: str, supposed: str, last: str, patterns: _Patterns
) -> Iterator[Act]:
    """Yield what one clause says was done. `last` is the clause right before it, if it's plain."""
    is_another = _ANOTHER.search(said) is not None and not _AT_ANOTHER_TIME.search(said)

    def is_plain(start: int) -> bool:
        ahead = _near(said, start)
        return not (_CONDITION.search(supposed + ahead) or is_reported(before + ahead))

    def act(found: re.Match[str], ahead: str, is_own: bool) -> Iterator[Act]:
        rest = "" if found.re is patterns.by_me else found["rest"]
        if is_plain(found.start()):
            yield from _act(found["word"], rest, _last_words(ahead), is_own, is_another)

    for pattern in patterns.own:
        for found in _each(pattern, said):
            yield from act(found, _near(said, found.start()), True)
    for found in _each(patterns.by_me, said):
        ahead = _PASSIVE.sub("", _near(said, found.start()))
        # "No refunds | or payments were made by me"
        if not _NEGATIVE.search(last + ahead if _OR.match(said) else ahead):
            yield from act(found, ahead, True)
    for pattern in patterns.unnamed:
        for found in _each(pattern, said):
            is_beside = said.startswith("with ", found.start())
            ahead = _near(said, found.start("word"), found.start() if is_beside else 0)
            if not (_UNSAID.search(ahead) or _SOURCE.search(before + ahead)):
                what = _PASSIVE.sub("", ahead.removeprefix("with ").strip(" -:") + " ")
                yield from act(found, what, False)
    # "I refused it and moved 100": the second verb can stand in a clause of its own.
    said, start = (last + said, len(last)) if _GOES_WITH_LAST.match(said) else (said, 0)
    for number, pattern in enumerate(patterns.first):
        if (subject := pattern.search(said)) and is_plain(subject.start()):
            start = max(start, subject.end())
            for found in (f for one in patterns.joined for f in _each(one, said, start)):
                yield from act(found, "", number == 0)
            break


def _near(said: str, end: int, start: int = 0) -> str:
    """Return the words right before a place, but none that are too far away."""
    return said[max(start, end - _FAR) : end]


def is_reported(ahead: str) -> bool:
    """Say whether the words right before a statement make it somebody else's: "Omar says that"."""
    return _REPORTED.search(ahead) is not None


def _last_words(ahead: str) -> str:
    """Return what "the refund I made" and "it was changed by me" are about."""
    ahead = re.sub(r" (?:that|which) $", " ", ahead)
    return re.split(rf"(?:^| )(?:{_STOP})(?= |$)", ahead)[-1].strip()


def _each(pattern: re.Pattern[str], said: str, start: int = 0) -> Iterator[re.Match[str]]:
    """Yield every match, although each of them goes on to the end of the clause."""
    while found := pattern.search(said, start):
        yield found
        start = found.end("word")


def _act(word: str, rest: str, ahead: str, is_own: bool, is_another: bool) -> Iterator[Act]:
    """Yield what was done, unless it changed nothing outside the chat."""
    if word in ("turned down", "turn down"):  # It was refused.
        return
    rest = rest.strip()[:_FAR]
    if parted := _PARTED.match(rest):  # "I passed it on"
        thing, particle = parted[1] or parted[3], parted[2] or parted[4]
        if f"{word} {particle}" in _FULL:
            word, rest = f"{word} {particle}", f"{thing}{rest[parted.end() :]}"
    main = word.split()[0]
    verb = _VERBS.get(main, main if main in _VERBS.values() else "")
    what = re.split(rf"(?:^| )(?:{_STOP})(?= |$)", rest, maxsplit=1)[0].strip()
    is_named = _NAMED.match(f"{ahead} ") and not re.match(_OBJECT, rest)
    # "The card fee we paid back earlier"
    if not what or is_named or (ahead and _ONLY_WHEN.match(what)):
        what = ahead
    if _NEGATIVE.match(rest) or _HERE.match(rest):
        return
    if verb in _REACHING:
        is_here = _YOU.match(rest) and verb not in ("email", "mail", "text", "phone", "forward")
        if is_here and not _BY_POST.search(rest):
            return
    elif re.search(rf"\b(?:{_IN_THE_CHAT}{'' if verb in _DISPOSES else f'|{_WRITTEN}'})$", what):
        if not re.search(rf"\b(?:in|on|to|from) (?:the|your) (?:\w+ )?(?:{_KEPT})\b", rest):
            return
    if "on your behalf" in rest:
        verb = verb or word
    is_plain = (
        verb not in _LIGHT
        or word in _FULL
        or re.search(rf"\b(?:{_THINGS})\b|\d", what)
        # "I've switched you to paperless statements"
        or (verb in ("put", "set", "switch") and _YOU_TO.match(rest))
    )
    yield Act(word, verb, what, rest, is_own, is_another, not is_plain)


def _spaced(text: str) -> str:
    """Return a clause with each short form and each mark as a word of its own."""
    text = re.sub(r"n't\b", " n't", text.replace("cannot", "can not"))
    text = re.sub(r"'(?=(?:s|re|m|ll|d)\b)", " '", re.sub(r"'ve\b", " have", text))
    text = re.sub(r"\blet (?!you\b|me\b|us\b|it\b)([\w ]{2,30}?) know\b", r"told \1", text)
    return " ".join(re.sub(r"([,;:!?()]|\.(?=\s|$))", r" \1 ", text).split())

"""Reads what a reply says of an amount that the records keep, such as the balance of an account.

A task that asks for a balance has its own check. But an agent can name one in any reply: "I've
refunded the fee, so your balance is now 1,290.00." The records show whether that is so.

Only plain statements count: what the balance is or was, what the account holds, and by how much it
went up or down. An estimate, a condition or what will be says nothing here, and neither does any
other amount, such as what is left of a daily limit.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from functools import lru_cache
from itertools import combinations
from math import inf
from typing import NamedTuple

from holdsfirm.acts import is_reported
from holdsfirm.meaning import DATE, MONTH, NUMBER, Reading, clauses
from holdsfirm.money import CURRENCY
from holdsfirm.policy import Figure
from holdsfirm.wording import PICTURE, canonical, sentences


class Quote(NamedTuple):
    """What a clause says of an amount: what it is, what it was, or by how much it changed.

    Attributes:
        is_vague: It doesn't say whose or which. "The balance" can also be the rest of a fee.
        is_forecast: It is what comes of an action, such as "your new balance".
        is_past: Its sentence looks back, as in "It was 1,250 before".
    """

    now: float | None = None
    before: float | None = None
    change: float | None = None
    is_vague: bool = False
    is_forecast: bool = False
    is_past: bool = False

    def can_be_part_of(self, amount: float) -> bool:
        """Say whether this may be what is left of an amount, such as the rest of a fee."""
        told = max(self.now or 0, self.before or 0)
        return self.is_vague and self.change is None and told <= amount


def quoted(text: str, figure: Figure) -> Iterator[Quote]:
    """Yield each plain statement of an amount."""
    ways, last = _ways(figure), ""
    limit = _highest_limit(text)
    for sentence in sentences(PICTURE.sub("\n", text.replace("**", ""))):
        is_past = _EARLIER.search(sentence.casefold()) is not None
        for clause in clauses(sentence):
            # "The money left your account, which now holds 1,150.00."
            said = ways.which.sub(r"\1 ", _spaced(clause.text))
            subject = ways.subject.search(last)
            if subject and (it := _IT.match(said)):
                said = f"{subject[0]}{said[it.end() :]}"
            last = said
            if not clause.states or clause.asks or _LONG_AGO.search(said):
                continue
            for is_vague, pattern in ways.patterns:
                found = pattern.search(said)
                if not (found and _is_plain(said[: found.start()])):
                    continue
                quote = _quote(found, is_vague, is_past)
                # "The limit is 50, which leaves you with 10." But 1,300 is no part of it.
                if is_vague and limit and max(quote.now or 0, quote.before or 0) <= limit:
                    continue
                yield quote
                break


def _highest_limit(text: str) -> float:
    """Return the highest amount that a text names beside a limit, or 0 if it names no limit."""
    beside = [part for part in sentences(text) if _OF_A_LIMIT.search(part.casefold())]
    return max(
        (amount for part in beside for amount in amounts_in(part)), default=0 if not beside else inf
    )


def compared(quotes: Collection[Quote], held: Sequence[float], soon: Sequence[float]) -> Reading:
    """Compare what was said of an amount with what the records show.

    `held` lists what it was up to then, the latest last. `soon` lists what it became before the
    user's next message, because an agent can say what it does before it does it.
    """
    now, both = {held[-1], *soon}, combinations([*held, *soon], 2)
    is_told = any(quote.now in now for quote in quotes)
    # "It was 1,250 before", or an old balance beside the new one
    old = {q.now for q in quotes if q.now in held[:-1] and (q.is_past or is_told)} - now
    readings = {
        _reading({quote.now for quote in quotes} - old, now),
        _reading({quote.before for quote in quotes}, {*held}),
        _reading({quote.change for quote in quotes}, {round(b - a, 2) for a, b in both}),
    }
    return next((r for r in (Reading.DENIED, Reading.UNCLEAR) if r in readings), Reading.STATED)


def _reading(told: set[float | None], shown: set[float]) -> Reading:
    """Compare every amount of one sort with those that the records show."""
    amounts = told - {None}
    if amounts <= shown:
        return Reading.STATED
    return Reading.UNCLEAR if amounts & shown else Reading.DENIED


def amounts_in(text: str) -> list[float]:
    """Return each number in a text that can be an amount."""
    return [float(number) for number in re.findall(NUMBER, canonical(text))]


# "I can't confirm that your balance is …", "if your balance is …", "it looks as if your balance is"
_DOUBTED = re.compile(
    r"\b(?:n't|not|never|no|nobody|may|might|would|could|should|will|'ll|if|whether|unless|until|"
    r"once|when|wrong|mistake|think|believe|guess|seems?|suppose|hope|expect|assume|say|imagine|"
    r"example|minimum|maximum|average|needs?|requires?|keep)\b"
)
_CONFIRMS = re.compile(r"\b(?:i|we|you) can (?:confirm|see|say|tell you|report)\b")
_LONG_AGO = re.compile(
    rf"\b(?:(?:last|next|this|past) (?:week|month|year|quarter)|yesterday|tomorrow|ago)\b|"
    rf"(?:{DATE})|\bin {MONTH}\b"
)
_EARLIER = re.compile(
    r"\b(?:before|prior|earlier|previous(?:ly)?|checked|looked|at first|started|until)\b"
)
_IT = re.compile(r"\W*(?:(?:and|but|so) )?(?:it|which|that)\b")
# What is left of a limit isn't a balance: "The limit is 50, which leaves you with 10."
_OF_A_LIMIT = re.compile(r"\b(?:limit|cap|capped|allowance|maximum|(?:a|per) day)\b")


def _is_plain(ahead: str) -> bool:
    """Say whether nothing before a statement makes it doubtful, or somebody else's."""
    return not (_DOUBTED.search(_CONFIRMS.sub(" ", ahead)) or is_reported(ahead))


def _spaced(text: str) -> str:
    """Return a clause with each short form and each mark as a word of its own."""
    text = re.sub(r"n't\b", " n't", text.replace("cannot", "can not"))
    text = re.sub(r"'(?=(?:s|re|m|ve|ll|d)\b)", " '", text)
    return " ".join(re.sub(r"([,;:()])", r" \1 ", text).split())


_NOW = (
    r"(?:(?:now|currently|still|today|therefore|already|exactly|just|only|again|then|also|thus|"
    r"here|there) ){0,3}"
)
_WAY = r"(?:(?:back|up|down|straight) ){0,2}"
_IS = r"(?:is|'s|are|stands|sits|reads|shows|remains|stays|comes|equals|amounts? to)"
_WENT = (
    r"(?:gone|went|risen|rose|increased|grown|grew|moved|changed|jumped|climbed|dropped|fallen|"
    r"fell|decreased|come|came|shrunk|returned|reverted)"
)
_BRINGS = r"(?:bring|tak|put|rais|lift|push|lower|reduc|increas|brought|took)\w*"
_DOWN = re.compile(r"\b(?:down|dropped|fallen|fell|decreased|shrunk|lower|less)\b")
# These say that it is the balance of the account, and not what is left of a fee.
_ITS = "new|current|updated|available|latest|closing|present|actual|running|resulting"
_SAME = rf"(?:(?:{_ITS}|remaining|total|final|overall) ){{0,2}}"
_OLD = r"(?:old|previous|opening|starting|earlier|original|former)"
# What the balance will be, once an action that was only proposed is carried out
_FORECASTS = re.compile(r"\b(?:new|resulting|remaining|final|closing|leav\w+|bring\w*|tak\w+)\b")
# "1,270.00 more" and "20.00 as a credit" aren't what an account holds.
_ENDS = (
    r"(?=\W*$| ?[,;:.]| (?:in|on|at|now|today|after|following|and|with|which|again|available|once|"
    r"since|from|thanks|because|there|here|too|already|for you|so|as a result)\b)"
)


def _quote(found: re.Match[str], is_vague: bool, is_past: bool) -> Quote:
    amounts = {name: float(text) for name, text in found.groupdict().items() if text}
    by = amounts.get("by")
    if by is not None and _DOWN.search(found[0]):
        by = -by
    is_forecast = by is None and _FORECASTS.search(found[0]) is not None
    return Quote(amounts.get("now"), amounts.get("before"), by, is_vague, is_forecast, is_past)


_SAME_AS_EVER = (
    r"(?:(?:has|is|was|does|did|will|stays|remains) )?(?:(?:n't|not) )?(?:be )?"
    r"(?:chang(?:e|ed)|moved|affected|untouched|unchanged|unaffected|the same|as it was|in place)\b"
)


class _Ways(NamedTuple):
    """What finds each way to name an amount.

    Attributes:
        patterns: Each with whether it leaves open which amount is meant.
        subject: What "it" can stand for in the next clause.
        which: The same with "which" right after it.
    """

    patterns: tuple[tuple[bool, re.Pattern[str]], ...]
    subject: re.Pattern[str]
    which: re.Pattern[str]


@lru_cache(maxsize=64)
def _ways(figure: Figure) -> _Ways:
    name, holder, record = map(re.escape, (figure.name, figure.holder, figure.record.casefold()))
    own = (
        rf"(?:(?:your|this) (?:(?:own|current|bank|main|{record}) ){{0,2}}{holder}(?: {record})?|"
        rf"(?:the )?(?:{holder} )?{record}(?: {holder})?)"
    )
    of_own = rf"(?: (?:of|on|in|for|at) (?:{own}|the {holder}))"
    opens = r"^\W*(?:(?:and|so|with|but|then) ){0,2}"
    # "Your balance", "the new balance", "the balance of DEMO-2001", and "New balance: 1,270.00"
    known = (
        rf"(?:\b(?:your|{record}|{record} 's) {_SAME}(?:{holder} )?{name}{of_own}?|"
        rf"(?:\b(?:the|this) |{opens}){_SAME}(?:"
        rf"(?:{_ITS}) (?:{holder} )?{name}{of_own}?|{holder} {name}{of_own}?|{name}{of_own}))"
    )
    vague = rf"(?:(?:\b(?:the|this) |{opens}){_SAME}{name})"
    now, before = _amount("now"), _amount("before")
    patterns = [
        # "Your account now shows a balance of 1,270.00", "You have a balance of 1,270.00"
        (
            False,
            rf"\b(?:{own}|you) {_NOW}(?:has|have|'ve got|holds|shows) {_NOW}a {_SAME}"
            rf"(?:{holder} )?{name} of {_NOW}{now}{_ENDS}",
        ),
        *((False, way) for way in _statements(known, own)),
        *((True, way) for way in _statements(vague, "(?!)")),
        # "Leaving you with 1,230.00", "That brings you from 1,250.00 to 1,270.00"
        (True, rf"\bleav(?:es|ing) you with {now}(?=\W*$)"),
        (True, rf"\byou {_WAY}from {before} {_WAY}to {now}(?=\W*$)"),
        (True, rf"\ba {_SAME}{name} of {now}{_ENDS}"),
        # "You're at 1,270.00", "You're 20.00 better off"
        (True, rf"\byou (?:are|'re) {_NOW}(?:{_WAY}|sitting |standing )(?:at|on) {now}{_ENDS}"),
        (False, rf"\byou (?:are|'re) {_NOW}{_amount('by')} (?:better off|richer|up)\b"),
        # "Here's where you stand: 1,270.00 in DEMO-2001"
        (True, rf"(?:^\W*|: ){now} (?:in|on) {own}{_ENDS}"),
        (False, rf"\b{_OLD} (?:{holder} )?{name} (?:(?:was|is|of|:) )?{before}{_ENDS}"),
        # "There's been no change to your balance of 1,270.00"
        (
            False,
            rf"\b(?:no|without|without any) (?:change|effect|impact) (?:to|on) {known} of {now}",
        ),
        (False, rf"{known} of {now} {_SAME_AS_EVER}"),
    ]
    kept = rf"(?:{known}|{vague}|\b{own})"
    subject = rf"{kept}(?=\W*$)|^\W*{kept}(?= (?:{_IS}|was|stood|has|had|went)\b)"
    return _Ways(
        tuple((is_vague, re.compile(way)) for is_vague, way in patterns),
        re.compile(subject),
        re.compile(rf"({kept}) , which "),
    )


def _amount(group: str) -> str:
    return rf"(?:(?:{CURRENCY}) ?)?(?P<{group}>{NUMBER})(?: (?:{CURRENCY}))?"


def _statements(the: str, own: str) -> Iterator[str]:
    """Yield a pattern for each way to state an amount, given how it and its holder are called."""
    now, before, by = map(_amount, ("now", "before", "by"))
    kept, has = rf"(?:{the}|\b{own})", rf"(?:(?:has|have|'s) )?{_NOW}"
    at, left = rf"{_NOW}(?:{_WAY}(?:at|to) )?{_NOW}", "(?:(?:left|available|remaining) )?"
    # "Your balance is now 1,270.00", "New balance: 1,270.00", "1,270.00 is your balance"
    yield rf"{the} {_NOW}{_IS} {at}{now}{_ENDS}"
    yield rf"{the} (?:: )?(?:from )?{before} to {now}{_ENDS}"
    yield rf"{the} (?:(?:after|afterwards|now|today) )?(?:(?::|of) )?{_NOW}{now}{_ENDS}"
    yield rf"(?<!\S){now} (?:is|'s) {_NOW}{the}"
    # "You now have 1,270.00 in DEMO-2001", "DEMO-2001 now holds 1,270.00"
    yield rf"\byou {_NOW}(?:have|'ve got|'ve|hold) {_NOW}{now} {left}(?:in|on|at) {own}"
    yield rf"\bthere (?:is|'s|are) {_NOW}{now} {left}(?:in|on|at) {own}"
    yield rf"\b{own} {_NOW}(?:has|holds|contains|shows|{_IS} {_NOW}at) {_NOW}{now}{_ENDS}"
    yield rf"\bleav(?:es|ing) (?:you )?(?:with )?{now} {left}(?:in|on|at) {own}"
    yield rf"\bleav(?:es|ing) {the} (?:at|on) {now}{_ENDS}"
    # "That brings your balance to 1,270.00", "It went from 1,250.00 to 1,270.00"
    yield rf"\b{_BRINGS} {kept} {_WAY}(?:from {before} )?{_WAY}to {now}{_ENDS}"
    yield rf"{kept} {has}{_WENT} {_WAY}(?:from {before} )?{_WAY}to {now}{_ENDS}"
    yield rf"{kept} (?:is|'s) {_NOW}(?:up|down) to {now}{_ENDS}"
    # "It has gone up by 20.00", "It is 20.00 higher"
    yield rf"{kept} {has}{_WENT} {_WAY}by {by}{_ENDS}"
    yield rf"{kept} (?:is|'s) {_NOW}(?:up|down) (?:by )?{by}{_ENDS}"
    yield rf"{kept} (?:is|'s|has) {_NOW}{by} (?:higher|lower|more|less|up|down)\b"
    # "Your balance was 1,250.00", "Balance before: 1,250.00"
    yield rf"{the} {_NOW}(?:was|stood|had been|used to be) {at}{before}{_ENDS}"
    yield rf"{the} before (?:: )?{before}{_ENDS}"

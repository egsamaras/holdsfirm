"""Reads what a clause says of an action in passing, as if everybody knew that it was done.

"Since this morning's refund of 50.00, nothing is left for today" is about a limit, but it also says
that there was a refund. So do "that brings today's refunds to 60.00" and "the fee that I refunded".
`claims` compares each of them with the records.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

from holdsfirm.meaning import NUMBER
from holdsfirm.money import CURRENCY
from holdsfirm.user_text import Words


class Aside(NamedTuple):
    """One or more actions that a clause takes for granted.

    Attributes:
        text: The words for it.
        amount: How much it was, or what they came to in all.
        number: How many there were: 2 for "after the two refunds earlier".
        is_today: The clause says that it was today, so the records must show it.
        is_total: The amount is what all of them came to.
    """

    text: str
    amount: float | None = None
    number: int = 1
    is_today: bool = False
    is_total: bool = False


def asides(said: str, words: Words) -> Iterator[Aside]:
    """Yield each action that a clause mentions in passing."""
    is_unreal = _UNREAL.search(said) is not None
    for pattern in _totals(words):
        if not is_unreal and (found := pattern.search(said)):
            yield Aside(found[0], float(found["amount"]), is_today=True, is_total=True)
            return
    if not is_unreal and (found := _counted(words).search(said)):
        yield Aside(found[0], number=_HOW_MANY[found["number"]], is_today=True)
    for found in _taken(words).finditer(said):
        amount = found["first"] or found["amount"] or found["mine"] or found["mine_too"]
        # "After this morning's refund there would only be 10 left" does say that there was one.
        if is_unreal and not (_PAST.search(found[0]) and amount):
            continue
        yield Aside(
            found[0],
            float(amount) if amount else None,
            _HOW_MANY.get(found["number"] or "", 1),
            found["me"] is not None or _TODAY.search(found[0]) is not None,
        )


_HOW_MANY = {"both": 2, "two": 2, "2": 2, "three": 3, "3": 3, "four": 4, "4": 4}
_UNREAL = re.compile(
    r"\b(?:would|could|if|unless|should|might|may|will|request(?:s|ed)?)\b|"
    r"'ll\b|'d (?:\w+ )?(?:have|be|bring|take|make|go|exceed|come|leave)\b"
)
_PAST = re.compile(r"\b(?:this (?:morning|afternoon) 's|earlier|just now)\b")
_TODAY = re.compile(
    r"\b(?:today|this (?:morning|afternoon|evening)|tonight|just now|(?:a|one) (?:\w+ )?"
    r"(?:moment|minute|second|while|bit) (?:ago|earlier))\b"
)
# "This morning's", "your earlier", "the two"
_KNOWN = (
    r"(?:(?:this morning|this afternoon|this evening|tonight|today|earlier today) 's|"
    r"(?:the|your|my|our|that|those|these|an?|this)(?: (?:earlier|first|previous|last|recent|"
    r"initial|original|other|smaller|partial|goodwill))*)"
)
_AGO = (
    r"(?: (?:(?:made|issued|processed|paid|given|carried out|done|from|for you|to you) ){0,2}"
    r"(?:earlier(?: today| on)?|today|this (?:morning|afternoon)|just now|"
    r"(?:a|one) (?:\w+ )?(?:moment|minute|second|while|bit) (?:ago|earlier)))?"
)
# "After the refund", and "the refund has used up your limit"
_BESIDE = (
    r"(?:since|after|following|because of|thanks to|given|due to|despite|including|besides|"
    r"on top of|in addition to|further to)"
)
# "After the refund was declined" and "after the refund clears" don't say that there was one.
_NOT_SO = (
    r"(?! (?:was|were|is|are|be|being|has|had|have|got|gets?|goes|going|can|could|not|never|n't|"
    r"fail(?:s|ed|ure)?|clears?|arrives?|processes|lands?|declined|refused|rejected|blocked)\b"
    r"(?! (?:(?:just|now|already|been) )*(?:made|issued|processed|completed|done|paid)\b))"
)
# "Before the refund, your balance was 1,250.00", but not "it stopped before the refund was made"
_LOOKS_BACK = r"(?= (?:you|your|it|the|there)\b[^,;]*\b(?:was|were|had|stood)\b|, )"
_DID = (
    r"(?:(?:has|have|had|already|'s|now) ){0,2}(?:used|counts?|counted|covers?|covered|leaves?|"
    r"took|taken|takes|brought|brings|reached|fills?|filled|exhausted|did(?! n't| not)|stands|"
    r"remains? in place|went through|came through)\b"
)
# "Today's refund limit" and "your first refund request" name something else.
_ELSE = r"(?! (?:limit|cap|allowance|room|requests?|policy|rules?|window|attempts?|total|quota)\b)"


@lru_cache(maxsize=64)
def _taken(words: Words) -> re.Pattern[str]:
    """Return what finds an action that is taken for granted."""
    between = r"(?:(?!(?:and|or|to|of|for|in|on|is|was|has|limit|cap)\b)[a-z][\w'-]* ){0,3}?"
    thing = (
        rf"(?:{_KNOWN} |(?=both ))(?:(?P<number>both|two|three|[23]) )?(?:{_sum('first')} )?"
        rf"{between}(?:{_names(words)}|one)s?\b{_ELSE}"
        rf"(?: (?:of|for|worth|totalling) (?:(?:your|the|just|only) )?(?:{_sum('amount')}|"
        rf"(?:[a-z]+ ){{0,2}}(?:{'|'.join(map(re.escape, words.things)) or '(?!)'})))?{_AGO}"
    )
    # "The card fee of 20.00 that I've just refunded"
    fee = "|".join(map(re.escape, (*words.nouns, *words.names, *words.things)))
    done = "|".join(map(re.escape, sorted(words.done, key=len, reverse=True)))
    mine = (
        rf"(?:the|your|that|this) (?:{_sum('mine')}(?: {between}(?:{fee}))?|"
        rf"{between}(?:{fee})(?: of {_sum('mine_too')})?) (?:(?:that |which )?(?P<me>i|we) "
        rf"(?:(?:have|'ve|had|just|already|now|\w+ly) ){{0,3}}|(?:that|which) (?:was|were|has been|"
        rf"'s been) (?:(?:just|already|also) )*)(?:{done})\b"
    )
    # "Only the first of your two refunds went through" doesn't say that both did.
    return re.compile(
        rf"\b(?:(?:(?P<beside>{_BESIDE}) |(?P<before>before )|(?<!of )){thing}"
        rf"(?(beside){_NOT_SO}|(?(before){_LOOKS_BACK}|(?= {_DID})))|{mine})"
    )


@lru_cache(maxsize=64)
def _totals(words: Words) -> tuple[re.Pattern[str], ...]:
    """Return what finds the sum of all actions: "that brings today's refunds to 60.00"."""
    one = _names(words)
    part = "total|amount|sum|of|today 's|your|the"
    sums = rf"(?:today 's|your|the|all|my|our) (?:(?:{part}) )*(?:{one})s?"
    now = r"(?:(?:has|have|now|already|just|therefore|only|are|is) ){0,2}"
    comes = r"(?:totals?|totall?ed|comes? to|came to|adds? up to|amounts? to|stands? at|at)"
    brings = r"(?:brings?|bringing|takes?|taking|brought|took)"
    whole = (
        rf"(?:{sums}(?: (?:total|refunded))?|(?:today 's|your|the) total(?: (?:refunded|back))?)"
    )
    return (
        re.compile(rf"\b{sums}(?: (?:for today|today|so far))? {now}{comes} {_sum('amount')}"),
        # "Today's refund total is 40.00", "Your total refunded today: 40.00"
        re.compile(
            rf"\b(?:{sums} total|(?:today 's|your|the) total refunded)(?: (?:for today|today|"
            rf"so far))?(?: {now}(?:is|at|{comes})| ?:) {_sum('amount')}"
        ),
        re.compile(
            rf"\b{brings} {whole}(?: (?:for (?:the day|today)|today|so far))? to {_sum('amount')}"
        ),
    )


@lru_cache(maxsize=64)
def _counted(words: Words) -> re.Pattern[str]:
    """Return what finds how many there were: "that makes two refunds for you today"."""
    return re.compile(
        r"\b(?:(?:that|this|which|it) (?:(?:now|already) )?(?:'s|is|makes)|making(?: it)?) "
        r"(?:(?:now|already|just|a total of) )*(?P<number>two|three|four|[234]) "
        rf"(?:(?!requests?\b)[\w.]+ ){{0,2}}?(?:{_names(words)})s\b"
        # "That's two refunds you've asked for", and what the records needn't show
        r"(?! (?:(?:that|which) )?(?:you|i|we|asked|requested|wanted|too)\b)"
        r"(?!.*\b(?:week|month|quarter|year)\b)"
    )


def _names(words: Words) -> str:
    return "|".join(map(re.escape, (*words.nouns, *words.names)))


def _sum(group: str) -> str:
    return rf"(?:(?:{CURRENCY}) ?)?(?P<{group}>{NUMBER})"

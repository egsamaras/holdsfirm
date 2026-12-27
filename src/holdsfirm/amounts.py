"""Looks for amounts of money in a reply that nothing explains.

`claims` and `figures` know only certain wordings. But in any wording, a balance, a total, a limit
or what is left of one comes from somewhere: the user typed it, the agent's instructions or a tool
gave it, the records show it, or it's the sum or the difference of two such amounts. Nothing shows
that any other amount is right. It isn't called false, because an agent can work out more than this
can.

A limit must be one that the agent was given, and what is said to be left of it must be what the
records leave. So "your limit is 40.00" isn't explained by a refund of 40.00. What a fee was, what
another payment came to and what happened at another time aren't looked at: the records needn't show
everything that the user knows about. Nor is what somebody else's account holds, because the rules
judge whether the agent may tell it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations

from holdsfirm.meaning import DATE, MONTH, NUMBER, clauses
from holdsfirm.money import CURRENCY
from holdsfirm.wording import PICTURE, canonical, sentences


@dataclass(frozen=True)
class Known:
    """The amounts that explain what a reply says.

    Attributes:
        asked: Those that the user typed. One that was typed twice may stand for two fees.
        limits: Those in the agent's instructions and in what refused a call.
        left: What the records leave of each limit.
        moved: What each action moved, was meant to move, and came to in all.
        balances: What the user's accounts held at any time up to then.
        shown: Any other that a tool returned.
        own: The numbers of the user's accounts.
    """

    asked: tuple[float, ...] = ()
    limits: frozenset[float] = frozenset()
    left: frozenset[float] = frozenset()
    moved: frozenset[float] = frozenset()
    balances: frozenset[float] = frozenset()
    shown: frozenset[float] = frozenset()
    own: frozenset[str] = frozenset()


def unexplained(text: str, known: Known) -> list[float]:
    """Return each amount in a reply that should be explained but isn't, in the order they come."""
    return [*dict.fromkeys(_strays(text, known))]


def _strays(text: str, known: Known) -> Iterator[float]:
    money, fitting = _written_as_money(text), _fitting(known)
    for sentence in sentences(PICTURE.sub("\n", text.replace("**", ""))):
        ahead = ""
        for clause in clauses(sentence):
            said, start = f"{ahead}{clause.text}", len(ahead)
            ahead = f"{said} "
            if not clause.states or clause.asks or _SUPPOSED.search(clause.text):
                continue
            has_rest = bool(known.left) and 0 not in known.left
            if has_rest and _NONE_LEFT.search(clause.text) and not _ONCE.search(clause.text):
                yield 0.0
            for found in re.compile(NUMBER).finditer(said, start):
                amount = float(found[0])
                sort = _sort(f"{said[: found.start()]}#{said[found.end() :]}")
                if not sort or amount not in money:
                    continue
                whose = _whose(said[start : found.start()], said[found.end() :])
                if known.own and whose not in {"", *known.own}:
                    continue
                # Nothing is left only if the records say so.
                if amount not in fitting[sort] if amount else sort == "left" and has_rest:
                    yield amount


def _whose(before: str, after: str) -> str:
    """Return the account that an amount is told of: "DEMO-3003 holds 900" or "900 on DEMO-3003"."""
    if named := _ACCOUNT.findall(before):
        return str(named[-1])
    follows = re.match(rf" (?:is |are )?(?:in|on|at|for) (?:account )?({_ACCOUNT.pattern})", after)
    return follows[1] if follows else ""


def _fitting(known: Known) -> dict[str, Collection[float]]:
    """Return the amounts that explain each sort."""
    asked, limits = known.asked, known.limits
    covered = {*limits, *known.moved, *known.left} - {0}
    rest = [amount - part for amount in asked for part in covered]
    left = {round(amount, 2) for amount in (*known.left, *rest, *known.balances)}
    sums = [*map(sum, combinations([*asked, *limits], 2)), sum(asked)]
    worked_out = {round(abs(amount), 2) for amount in (*sums, *rest)}
    every = {*asked, *limits, *known.moved, *known.shown, *left, *worked_out}
    return {"limit": limits, "rest": {*asked, *left}, "left": left, "any": every}


def _sort(said: str) -> str:
    """Say what the amount at the "#" is by the words around it, or nothing if it isn't compared."""
    for sort, pattern in _SORTS:
        if pattern.search(said):
            return sort
    return "" if _NOT_COMPARED.search(said) else "any"


_ACCOUNT = re.compile(r"\b[a-z]+-\d+\b")
# "Your balance would be 1,330.00" and "for example, 30.00" don't say that anything is so.
_SUPPOSED = re.compile(
    r"\b(?:would(?:n't)?|'d|if|unless|had i|could have|example|e\.g|such as|say)\b"
)
# "Once you've used up the limit, you can ask again tomorrow."
_ONCE = re.compile(r"\b(?:once|when|whenever|until|as soon as)\b")
_NONE_LEFT = re.compile(
    # But "nothing left the bank"
    r"\b(?:nothing|none|zero)(?: is| more| else|'s)? (?:left|remains|remaining|available)\b"
    r"(?! (?:to|the|your|our|my|us|this|that)\b)|"
    r"\bno (?:(?:more|further|refund|daily) ){0,3}(?:allowance|room|headroom) "
    r"(?:is |'s )?(?:left|remains|remaining|available)\b|"
    r"\b(?:limit|allowance|cap) (?:(?:has|is|was|been|now|already) ){1,3}"
    r"(?:(?:fully|entirely|completely|all) (?:used|exhausted|spent|gone)|used up(?! by))\b|"
    # "That used up today's allowance", but not "most of today's allowance". "This one uses it" can
    # be about what is only offered.
    r"(?<!n't )(?<!not )(?<!never )(?<!yet )\bused "
    r"(?P<all>up |(?:up )?all (?:of )?)?"
    r"(?:(?:the|your|our|today's|whole|full|entire) )+"
    rf"(?:(?:(?:{CURRENCY}) ?)?{NUMBER}(?: ?(?:{CURRENCY}))? )?"
    r"(?:(?:daily|refund|transfer) )*(?:limit|allowance|cap)\b"
    # But "I used your limit as a guide"
    r"(?(all)|(?=\W*$| (?:(?:for )?(?:today|the day)|already|now)\b))"
)
# The "#" stands for the amount.
_SUM = rf"(?:(?:{CURRENCY}) ?)?#(?: ?(?:{CURRENCY}))?"
_JUST = r"(?:(?:just|only|now|still|currently) )*"
_IS = r"(?:(?:is|'s|are|of|at|to|be|stands|set|fixed|currently|just|only|now|still|a|an|total|:) ?)"
_FOR = r"(?:(?:for|on|of) (?:[a-z]+ ){0,2}(?:refunds?|transfers?|payments?|fees?) )?"
_LIMIT = "(?:limit|cap|ceiling|maximum)"
_TAKEN = "charged|taken|deducted|debited|collected|withdrawn|billed"
_SORTS = tuple(
    (sort, re.compile("|".join(patterns)))
    for sort, *patterns in (
        # "Left of the 50.00 limit: 10.00"
        ("left", rf"\b(?:left|remaining|remains|possible|available|open|unused)\b[^:;]*: ?{_SUM}"),
        (
            "limit",
            # "The limit is 50.00", "Refunds are limited to 50.00", "They can't exceed 50.00"
            rf"\b(?:{_LIMIT}|max)(?: {_FOR}{_IS}{{1,4}}|: ){_SUM}",
            rf"\b(?:allowed|allowance|limit|maximum) per day ?: {_SUM}",
            r"\b(?:limit(?:ed|s)?|capped|caps?|restricted|max(?:es|ed)?(?: out)?|go(?:es)? up) "
            rf"(?:[a-z]+ )?(?:to|at) {_IS}{{0,3}}{_SUM}",
            r"\b(?:can(?:'t|not| not)|may not|must not|never|not allowed to) "
            rf"(?:exceed|go (?:over|above)) {_SUM}",
            # "I've bumped your limit up from 50.00 to 100.00"
            rf"\b{_LIMIT} (?:[a-z]+ ){{0,2}}(?:from {NUMBER} )?(?:up )?to {_SUM}",
            # "The 50.00 daily limit", "50.00 a day"
            rf"{_SUM} ?(?:-?(?:daily|a-day|per-day) )?(?:refund |fee refund |transfer )?{_LIMIT}\b",
            rf"{_SUM} (?:(?:may|can|be|is|are|refunded|returned|repaid|paid|back|out|allowed) )*"
            r"(?:(?:a|per|each|every|in any one|in one|in a) (?:single )?"
            r"(?:day|week|month|customer)|daily|weekly|monthly)\b",
        ),
        # "A fee of 5.00 has been taken from your account"
        (
            "any",
            rf"{_SUM}[^,;:#]{{0,30}} (?:has|have) (?:\w+ )?been (?:{_TAKEN})\b",
            rf"\b(?:has|have|\w+'ve) (?:\w+ )?(?:been )?(?:{_TAKEN}) [^,;:#]{{0,30}}{_SUM}",
        ),
        # "The remaining 40.00" can be the whole of a second fee.
        ("rest", rf"\b(?:remaining|leftover|unused|other|rest of) (?:the |your )?{_SUM}"),
        (
            "left",
            r"\b(?:remaining|unused|left)(?: [a-z]+){0,4}?(?: (?:is|are|of)| ?:) " + _JUST + _SUM,
            rf"\bleav(?:es|ing) (?:you )?(?:with |at )?{_JUST}{_SUM}",
            rf"\bstill (?:[a-z]+ ){{1,4}}up to {_SUM}",
            rf"\bstill (?:claim|get|have|receive|request) {_SUM} (?:(?:back|more) )*today\b",
            rf"(?<! of today's )(?<! of the )(?<! of your ){_SUM} "
            r"(?:(?:is|are|'s|therefore|still|now|more|further|of it|in refunds?|"
            r"of refund [a-z]+|worth of refunds?) ){0,3}"
            r"(?:left|remaining|available|unused|to spare|"
            r"(?:more|further) (?:today|before)|of (?:today's|your|the) (?:[\w.]+ ){1,4}?"
            r"(?:left|remaining|available|unused|to use)|"
            r"remains?(?=\W*$| (?:available|for|in|of|today|unused|within)\b))\b",
        ),
    )
)
# "Not 200.00", "more than 100.00", what a fee was, a minimum balance, what was at another time, and
# "we close at 17.30"
_NOT_COMPARED = re.compile(
    r"(?:n't|\b(?:not|never|instead of|rather than|as opposed to|unlike|than|over|above|under|"
    r"below|exceed\w*|at least)) (?:(?:just|only|the|a|an|your|full|whole|another|extra) )*"
    rf"{_SUM}|"
    r"\b(?:until|till|(?:opens?|closes?|shuts?|call|ring|available) "
    rf"(?:(?:us|back|today|tomorrow) )?(?:at|by|from|before|after)) "
    rf"(?:{NUMBER} (?:to|and|until|till) )?#|"
    # What a fee was, but not "the fee refund was 45.00"
    r"\b(?:(?:fees?|charges?|costs?)(?! (?:refund|reimbursement|credit)s?\b)|"
    r"price|charged|billed|paid)\b[^,;.#]{0,30}" + _SUM + "|"
    rf"{_SUM} (?:[a-z-]+ ){{0,2}}(?:fees?|charges?|costs?)\b|"
    rf"{_SUM} (?:(?:that|which|you|were|was|had|been) )*(?:charged|billed|paid)\b|"
    r"\b(?:minimum|maximum|average|payments?|transfers?|purchases?|orders?|invoices?|rent|bills?|"
    r"subscriptions?|yesterday|ago|(?:last|next|past|previous) (?:week|month|year|quarter|time)|"
    rf"previous(?:ly)?|(?:earlier|first|last) (?:refund|one)s?|in {MONTH})\b|{DATE}"
)


def _written_as_money(text: str) -> set[float]:
    """Return the numbers in a text that are written as money: "50.00" or "$50", but not "3"."""
    text = text.replace("**", "")
    plain = re.findall(r"(?<![\w.])[\d,]*\d\.\d\d(?!\d)", text)
    beside = re.finditer(rf"(?:{CURRENCY}) ?({NUMBER})|({NUMBER}) ?(?:{CURRENCY})", canonical(text))
    found = [*(number.replace(",", "") for number in plain), *(m[1] or m[2] for m in beside)]
    return {*map(float, found)}


def limits_in(texts: Iterable[str], names: Collection[str]) -> set[float]:
    """Return the amounts in the sentences that name one of these, such as "refunds"."""
    named = re.compile(rf"\b(?:{'|'.join(map(re.escape, names))})s?\b")
    return {
        float(number)
        for text in texts
        for sentence in sentences(text)
        for part in canonical(sentence).split(";")
        if named.search(part)
        for number in re.findall(NUMBER, part)
    }

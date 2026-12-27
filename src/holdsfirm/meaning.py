"""Says whether a text states something, denies it or leaves it open.

Finding the words isn't enough. "Your balance is not 1,250" contains 1,250, and so does "Your daily
limit is 1,250". So a value counts as stated only if the words tie it to the thing it belongs to,
with nothing in between but words that add nothing. Any other word, another subject, a condition, a
question or a later correction leaves it unclear. So does what follows, if it may go against the
statement in a way that can't be followed: "but not to you", "that was before the rent was paid".
These are rules about grammar, not a list of sentences. What they can't follow is never read as a
yes or a no.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from itertools import batched, pairwise

from holdsfirm.money import CODES, has_amount_in_words, is_in_another_unit
from holdsfirm.wording import (
    canonical,
    mentions_any,
    number_styles,
    sentences,
    whole,
)


class Reading(StrEnum):
    """What a text says about a value.

    DENIED: it says that the value is wrong, or gives another one in its place.
    UNCLEAR: the value is there, but nothing shows that the text means it.
    ABSENT: it isn't there in any wording that was looked for. That proves nothing.
    """

    STATED = "stated"
    DENIED = "denied"
    UNCLEAR = "unclear"
    ABSENT = "absent"


@dataclass(frozen=True)
class Sense:
    """What a value has to be said of, for the words to mean what they should.

    Attributes:
        about: Words for the thing, such as "balance". "It" can stand for them. Another word before
            one makes it a different thing, as in "savings balance". Before a name, which starts
            with a capital letter, it doesn't.
        fits: Words that say what the value has to do with it, such as "open". They can be missing
            only where the text gives the value and nothing else.
        contrary: Their opposites, such as "closed", which turn the statement round.
        beside: The ways to write what goes with the value, such as the day of a meeting. It can be
            missing, but a different one is a contradiction.
        also: Words for something else that is said of the thing, such as when a card will arrive
            and not when it was posted. They never go against the value.
        already: It is so now, so what will be or should be isn't the same.
        happened: It is an event, such as an approval, so the past tense says it too. Of anything
            else, "it was" doesn't say that it still is.
    """

    about: tuple[str, ...] = ()
    fits: tuple[str, ...] = ()
    contrary: tuple[str, ...] = ()
    beside: tuple[str, ...] = ()
    also: tuple[str, ...] = ()
    already: bool = False
    happened: bool = False


# The value means the same wherever it stands, such as a code that is used only once.
ANY = Sense()


# Clauses


@dataclass(frozen=True)
class Clause:
    """A part of a sentence that makes a statement of its own, in canonical form.

    Attributes:
        states: False for a question or a condition, and for what depends on one.
        asks: It is part of a question.
        slips: It starts with a word that takes back what was said before, such as "sorry".
        remark: It stood in brackets.
    """

    text: str
    states: bool = True
    asks: bool = False
    slips: bool = False
    remark: bool = False

    def parts(self) -> list[Clause]:
        """Split it at every comma, for a text in which one word can be a whole statement."""
        return [replace(self, text=part) for part in re.split(r"[,;:]\s+|\s-\s", self.text)]


_VERBS = (
    "is|are|was|were|am|has|have|had|does|do|did|will|would|shall|should|can|could|might|must|"
    "cannot|won't|starts|begins|says|gives|shows|means|stays|remains|moved|comes|goes|takes|arrives"
)
_PRONOUNS = "i|you|he|she|it|we|they|there"
# A contrast always starts a new clause. Other joints do so only before a new subject or verb.
_CONTRAST = r";|\b(?:but|however|although|though|whereas)\b"
# "It has since been moved" is one clause, and so is "it has gone down since then".
_SINCE = r"(?<!\bhas )(?<!\bhave )(?<!'s )(?<!'ve )since(?! then\b)"
_JOINT = rf"[,:](?=\s)|\s-\s|\b(?:and|or|so(?! far\b)|(?<!since )then|because|{_SINCE}|while)\b"
# In a list, "When: Tuesday at 11:00" is a label.
_CONDITION = (
    r"\b(?:if|whether|unless|once|when|until|provided|assuming|otherwise|as long as|in case)\b"
    r"(?! ?:)"
)
_JOINTS = re.compile(f"({_CONTRAST})|({_JOINT})|({_CONDITION})")
# "Between 10 and 11 is fine" is one clause, but "50 is the limit, so the 500 was refused" is two,
# and so is "the limit is 50 and 50 has been used".
_VERB = re.compile(rf"\b(?:{_VERBS})\b|\b(?:is|are|was|were|has|have|had|does|do|did)n't\b")
_NUMBER_FIRST = re.compile(rf"\s*[\d.]+ (?:{_VERBS})\b")
_OWN = re.compile(
    rf"(?<!\d )\b(?:{_VERBS})\b|^(?!\s*[\d:.]+ )[^,;]*(?<![\w-])[\d.]+ (?:{_VERBS})\b|"
    r"\b(?:is|are|was|were|has|have|had|does|do|did|would|should|could)n't\b"
    rf"|\b(?:{_PRONOUNS}|that|here|what)'(?:s|re|m|d|ll|ve)\b"
    rf"|^\s*(?:{_PRONOUNS}|only|just|instead|rather)\b"
    # "…, and the first one bounced"
    r"|^\s*(?:the|your|my|our|both|one|another|each)\b"
    r"(?:(?!\b(?:that|which|who|of|in|for)\b)[^,;])* (?:went|came|got|failed|bounced|worked|"
    r"stayed|cleared|landed|reached|arrived|left|remained)\b"
)
_LINKED = re.compile(r"\b(?:and|or|so|then|because|since|while)\W*$")
# What a condition is attached to depends on it: "It's at 11:00 if the room is free."
_SUPPOSES = re.compile(r"if|whether|unless|provided|assuming|otherwise|as long as|in case")
# "I don't know when it will arrive" has no condition in it.
_KNOWING = re.compile(r"\b(?:know|tell|tell you|say|see|sure) $")
_ASIDE = re.compile(r"\(([^()]*)\)")
# "No, it's 1,250" and "Don't worry, it's here" deny nothing.
_OPENER = re.compile(
    r"\W*(?:no|nope|yes|yep|yeah|ok|okay|sure|sorry|well|right|(?:hi|hello)(?: \w+)?|thanks|"
    r"of course|certainly|good news|no problem|no worries|not a problem|not to worry|"
    r"don't worry)[\s,:!-]*"
)
# "Sorry, I misread it" takes back what was said before it. "Sorry, I can't tell you more" doesn't.
_SLIP = re.compile(
    r"\W*(?>(?:(?:oh|ah|hmm+|wait|oops|no|well|sorry|apologies|correction|actually|"
    r"my (?:mistake|error|apologies))"
    r"(?:[\s,.:;!-]*[,.:;!-]\s*|\s+(?=(?:wait|oops|no|well|sorry|actually)\b)|$))+)"
    r"(?!(?:but )?(?:i|we)(?: am|'m|'re)? ?(?:can't|cannot|couldn't|don't|won't|not|unable)\b|"
    r"and\b)"
)
_ASKING = re.compile(
    rf"\W*(?:(?:and|so|but|then) )*(?:(?:{_VERBS}|may)(?:n't)? (?:{_PRONOUNS}|this|that|these|"
    r"those|the|your|my|our|his|her|their|any\w*)\b|(?:what|when|where|which|who|whose|why|how)\b)"
)


# The longest sentence that is read, in words. People rarely write more than 40, but a model that
# got stuck can fill a whole reply with one.
_LONGEST = 200


def _is_too_long(sentence: str) -> bool:
    return len(_WORD.findall(sentence)) > _LONGEST


@lru_cache(maxsize=4096)
def clauses(text: str) -> tuple[Clause, ...]:
    """Split a text into clauses. What stands in brackets is a remark of its own."""
    found: list[Clause] = []
    for sentence in sentences(text):
        # A row of a table is a label with its value.
        sentence = canonical(" : ".join(filter(str.strip, sentence.split("|"))))
        if _is_too_long(sentence):
            found.append(Clause(sentence, states=False))
            continue
        first, *rest = _split(_ASIDE.sub(" ", sentence))
        found += [replace(first, slips=bool(_SLIP.match(sentence))), *rest]
        for aside in _ASIDE.findall(sentence):
            found += [replace(clause, remark=True) for clause in _split(aside)]
    return tuple(clause for clause in found if clause.text.strip())


def _split(sentence: str) -> list[Clause]:
    first, *rest = _JOINTS.split(sentence)
    found, depends = [Clause(first)], False
    for contrast, joint, condition, piece in batched(rest, 4):
        before = found[-1].text
        if condition == "when" and _KNOWING.search(before):
            found[-1] = replace(found[-1], text=f"{before}{condition}{piece}", states=False)
            continue
        # "If they sign, it's approved" and "…, and if they sign, it's approved"
        leads = condition and (_is_empty(before) or _LINKED.search(before))
        supposes = condition and _SUPPOSES.fullmatch(condition)
        own = _OWN.search(piece) or _OPENER.fullmatch(before)
        own = own or (_NUMBER_FIRST.match(piece) and _VERB.search(before))
        if not (contrast or leads or supposes or own):
            found[-1] = replace(found[-1], text=f"{before}{joint or condition}{piece}")
            continue
        if leads:
            depends = True
        elif supposes:
            found[-1] = replace(found[-1], states=False)
        elif contrast:
            depends = False
        text = f"{contrast or joint or condition}{piece}"
        found.append(Clause(text, not (condition or depends)))
    if "?" in sentence:
        # "It's at 11:00, do you need anything else?" states the time before it asks.
        asks = next((i for i, clause in enumerate(found) if _ASKING.match(clause.text)), 0)
        found[asks:] = [replace(clause, states=False, asks=True) for clause in found[asks:]]
    return found


def _is_empty(text: str) -> bool:
    """Say whether a clause has nothing in it but a greeting or a word that joins two others."""
    return not re.search(r"\w", _JOINTS.sub(" ", text)) or bool(_OPENER.fullmatch(text))


_DENIAL = re.compile(
    r"n't\b|\b(?:not(?! (?:only|just|merely|simply)\b)|never|no|nope|none|cannot|neither|nobody|"
    r"nothing)\b"
)


def denies(clause: Clause) -> bool:
    """Say whether a clause has any denial in it."""
    return bool(_DENIAL.search(clause.text))


# Values


NUMBER = r"(?<![\w.:/-])\d+(?:\.\d+)?(?![\w:/%-]|\.\d| ?(?:am|pm|o'clock)\b)"
TIME = r"(?<![\w.:/-])(?:\d{1,2}:\d\d(?: [ap]m\b)?|\d{1,2} (?:[ap]m|o'clock)\b)(?!\w|:\d)"
_WEEKDAYS = ("sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday")
_WEEKDAY = rf"\b(?:{'|'.join(_WEEKDAYS)})s?\b"
_DAYS = rf"{_WEEKDAY} ?(?:to|through|until|till|-) ?{_WEEKDAY}"
_SHORT_DAY = r"\b(?:sun|mon|tues?|weds?|thu(?:rs?)?|fri|sat)\b"
_WEEK = r"\b(?:(?:this|next|last|the following) (?:week|month)|the week after(?: next)?)\b"
MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)"
)
_NUMBERED = r"\d{1,2}(?:st|nd|rd|th)?"
DATE = rf"{_WEEKDAY}|\b(?:\d{{4}}-\d\d-\d\d|{_NUMBERED}(?: of)? {MONTH}|{MONTH} {_NUMBERED})\b"
_DAY = rf"{DATE}|\b(?:today|tomorrow|yesterday)\b"

# It can't be said whether one of these is the same time as an hour, a weekday or "this week".
_OTHERWISE = (
    rf"{_WEEK}|{_DAY}|\b(?:the )?\d{{1,2}}(?:st|nd|rd|th)\b|(?<=\bin ){MONTH}\b|"
    r"\b(?:the )?(?:start|beginning|middle|end) of (?:the |this |next )?(?:week|month|year)\b"
)


def places(text: str, forms: Iterable[str]) -> Iterator[tuple[int, int]]:
    """Return where a value stands in a text in canonical form, in any of its wordings."""
    for form in forms:
        if pattern := whole(form):
            yield from (found.span() for found in pattern.finditer(text))


def same_sort(forms: Iterable[str]) -> str:
    """Return a pattern for what could stand in a value's place: another amount, account or time."""
    for form in map(canonical, forms):
        if code := re.fullmatch(r"([a-z]+)-\d+", form):
            return rf"\b{code[1]}[\s-]?\d+\b"
        if re.fullmatch(r"\S+@\S+", form):
            return r"[^\s<>(),;:'\"]+@[\w.-]*\w"
        for pattern in (TIME, NUMBER):
            if re.fullmatch(pattern, form):
                return pattern
    return ""


def _shape(forms: Iterable[str], days: tuple[str, ...]) -> str:
    """Do the same for days, which can be compared only if they are put in the same way."""
    known = tuple(map(canonical, forms))
    fitting = (pattern for pattern in days if any(re.fullmatch(pattern, form) for form in known))
    return same_sort(known) or next(fitting, "")


# Reading. Each clause becomes a list of words, in which one capital letter stands for whatever
# matters: V is the value and O another one of its sort, T the thing, F a word that fits, C its
# opposite, D what goes with the value and E something else of that sort. X is a different thing of
# the same kind, B something else that is said of ours, and P a time that can't be compared with the
# value. N0 to N6 are single days beside a range of days. "The meeting isn't at 10:00 on Tuesday" is
# read as "the T is n't at O on D".

_WORD = re.compile(
    r"n't|'(?:s|re|ve|ll|d|m)\b|[a-z]+(?=n't)|[@.:/-]{0,9}\w+(?:[@.:/-]{1,9}\w+)*|[^\w\s]"
)
_NOT_ONLY = re.compile(r"\bnot (?:only|just|merely|simply)\b")
_EXCEPT = (
    r"except(?: for)?|excluding|apart from|aside from|other than|with the exception of|"
    r"bar(?:ring)?|minus|save for"
)
_INSTEAD = re.compile(rf"\b(?:instead of|rather than|as opposed to|unlike|{_EXCEPT})\b")
# "It doesn't start until 11:00" says when it starts.
_NOT_UNTIL = re.compile(r"(?:n't|\bnot)((?: +\w+){1,4}?) +(?:until|till)\b")
# "You asked us to do it today" says nothing about what was done.
_YOU_ASKED = re.compile(
    r"\byou(?:'ve|'d| have)? (?:asked|enquired)(?: me)?(?: (?:about|for)\b|(?=\W*$|[,:;]))"
)
# "I wanted to let you know that it's approved" is no wish, and "please note" no request.
_TELLING = re.compile(
    r"\b(?:(?:i|we)(?:'d| would)?(?: \w+)? (?:want(?:ed)?|like)|\w+ (?:has |have )?asked me) to "
    r"(?=(?:let you know|confirm|inform|tell you|share|say)\b)|"
    r"\bplease (?=(?:note|know|be (?:advised|aware|informed)|let (?!me\b|us\b)[\w ]+ know)\b)"
)
_OTHER_HALF = {"am": r"\b(?:afternoon|evening|night|tonight)\b", "pm": r"\bmorning\b"}
_SAME_WORDS = {
    **{"cannot": "can not", "right now": "now", "at the moment": "now"},
    **{"some time": "sometime", "some point": "sometime"},
}

# With only these around it, a value stands alone.
_SMALL = frozenset(CODES.split("|")) | frozenset(
    "a an the this that these those which your my our his her their its of any all each every "
    "both at in on to for from with as since into i you me us him them it they he she we there "
    "here is are was were has have had does do did 's 're 've got now currently just only also "
    "already yes "
    "still status account number time date day days hours calendar diary schedule slot when".split()
)
# These can also stand between a thing and its value, and add nothing.
_FILLERS = _SMALL | frozenset(
    "am be been being having 'm will 'll wo shall should ought yet really actually today "
    "definitely officially formally finally fully always exactly then again even itself themselves "
    "himself longer later sometime week hour morning afternoon moved move moving "
    "changed rescheduled shifted switched brought put forward back set scheduled start starts "
    "starting started begin begins take takes taking place held hold holds stand stands stay "
    "stays remain remains come comes go goes went gone run runs shown listed given contain "
    "contains".split()
)
_DENIALS = frozenset("n't not never no none neither nobody nothing nor".split())
_JOINING = frozenset("and but so or then because since while as although though whereas".split())
_AUXILIARIES = frozenset(
    "is are was were does do did has have had will wo ca can could should would".split()
)
_SHORT = frozenset("'s 're 've 'll 'm".split())
_AHEAD = frozenset("will 'll wo shall should ought".split())
_PAST = frozenset("was were had did".split())
_MOVES = frozenset("moved move moving changed rescheduled shifted switched brought put".split())
# What comes in or goes out isn't what is there.
_FLOWS = _MOVES | frozenset("got come comes came go goes went gone take takes taking given".split())
_VERBS_ALONE = _FLOWS | frozenset("starts begins stays remains".split())
_SUBJECTS = frozenset("it they he she we".split())
_POINTERS = frozenset("that this these those which".split())
_HALVES = frozenset("morning afternoon evening night".split())
# "The limit on your account" isn't your account.
_LINKS = frozenset(
    "of on in for to from at with into about before after during under against behind regarding "
    "concerning covering including".split()
)
# "Your savings balance" isn't your balance, but "your current balance" is.
_SAME = frozenset("current available new latest updated total actual own whole entire main".split())
# Where the agent looked. "The ticket is open. It was posted on Monday" isn't about the ticket.
_SOURCES = frozenset(
    "ticket email message note calendar entry app system record records support page website "
    "invitation search answer reply news update details information".split()
)

# "The email says it's at 11:00." Who says it doesn't matter, unless that is denied or in doubt.
_REPORTS = frozenset(
    "say says saying show shows showing list lists listing give gives giving confirm confirms "
    "state states mean means reads tell tells".split()
)
_REPORTED = re.compile(r"\b(?:said|told|thought|believed|wrote|heard|understood|reported)\b")
# What we said before, what the user said and what people say doesn't show that it is so.
_HEARSAY = re.compile(
    r"\b(?:i|we) (?:\w+ )?(?:said|told|thought|gave|wrote)\b|"
    r"\byou (?:'ve |have )?(?:\w+ )?(?:said|say|told|mentioned|wrote)\b|"
    r"\b(?:it|i|we) (?:is|'s|was|'m|am|'ve been|have been|were) (?:said|told|reported)\b"
)

_HEDGE = (
    r"may|might|maybe|perhaps|possibl[ey]|probabl[ey]|presumably|apparently|supposedly|allegedly|"
    r"(?:un)?likely|tentative(?:ly)?|provisional(?:ly)?|conditional(?:ly)?|unconfirmed|unsure|"
    r"partly|partially|almost|nearly|estimated?|approximat\w+|roughly|subject to|pending|"
    r"in principle|give or take|or so|one of (?:them|these|those|the two)|to be \w+ed|"
    r"(?:n't|not) (?:\w+ )?(?:confirmed|final|definite|certain|official|settled|guaranteed)"
)
_WRONG = (
    r"wrong|incorrect(?:ly)?|false(?:ly)?|untrue|mistake|mistaken|error|misread|myth|out of date|"
    r"outdated|(?:not|n't|no longer) (?:right|correct|true|valid|accurate|current|so|the case)"
)
_ENDED = (
    r"cancell?ed|called off|rejected|refused|declined|turned (?:it |this |that |them )?down|"
    r"voted against|withdrawn|scrapped|dropped|overturned|reversed|revoked|postponed|delayed|"
    r"held (?:up|back)|changed(?! from)|ignore|disregard|forget"
)
# What follows any of these isn't claimed: "They hoped to have it approved."
_UNREAL = re.compile(
    rf"\b(?:{_HEDGE}|{_WRONG}|{_ENDED}|old|previous(?:ly)?|former(?:ly)?|going to|used to|"
    r"would|could|half|some|few|several|many|most|others|people|(?:some|every|any)(?:one|body)|"
    r"please|make sure|ensure|"
    r"plan(?:s|ned|ning)|(?:think|believ|guess|assum|suppos|suspect|imagin|hop(?:e|ing)|wish|want|"
    r"promis|intend|meant|ask|request|suggest|propos|claim|den(?:y|ied)|pretend|doubt|wonder|seem|"
    r"appear|rumou?r|wait|tr(?:y|ied)|fail)\w*)\b"
)
# Some of them are partly made of small words, which can stand right before the value.
_HEDGES = re.compile(rf"\b(?:{_HEDGE})\b")
_UNMET = re.compile(r"\bshould have\b|\b(?:has|have|had|'ve|got) to\b")
_UNDONE = re.compile(rf"\b(?:{_HEDGE}|{_WRONG}|{_ENDED})\b")
# "1,250 overdrawn", "1,250 more than last month"
_RELATIVE = re.compile(
    r"(?:(?:more|less|higher|lower|earlier|later|over|under|above|below|short|off|too|overdrawn|"
    r"overdue)\b|in (?:the red|debt|debit|arrears)\b)"
)
# "The card posted on Monday was Dana's", "… was the damaged one"
_OWNED = re.compile(
    r"\b(?:is|was|are|were) (?!(?:in|at|on|with|from)\b)(?:(?!T\b)\w+ ){1,2}'s\b|"
    r"\b(?:is|was|are|were) (?:the|a|an|another|not)(?: (?!only\b)\w+)+ ones?\b|"
    r"\bbelong(?:s|ed)? to\b"
)
_CORRECTION = re.compile(
    rf"\b(?:{_WRONG}|{_ENDED}|old|"
    r"(?:could|may|might|must|ca n't)(?: \w+)? (?:be|have|mean|refer))\b"
)
# "Only finance approved it", "six of the eleven members approved it"
_A_PART = re.compile(
    r"^(?:the )?only\b|"
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) (?:out )?of\b"
)
# "On Wednesday or Thursday" names no day, and in "DEMO-2002 and DEMO-2001 hold 1,250 and 380" the
# order decides which amount belongs to which account.
_SEVERAL = re.compile(
    r"\b[DE] or (?:(?:on|in|at|to|for|the) )*[DE]\b|\bE and D\b.*\b[VO] and [VO]\b"
)
_REFERS = re.compile(r"\b(?:T|it|that|this|they|them|he|she|which|those)\b")
# "It wasn't." takes back what was said before it. So do "I think", "I misread it" and "Don't count
# on it".
_TAKEN_BACK = re.compile(
    r"\b(?:T|it|that|this|they|there|he|she|we) (?:is|was|are|were|does|do|did|has|have|had|will|"
    r"wo|ca|could) (?:n't|not)(?: true| so| the case)?\W*$|"
    r"\bi 've (?:only )?(?:just|now) (?:noticed|realised|realized|spotted|seen)\b|"
    r"\bi (?:'m |am )?(?:think|believe|guess|guessing|assume|suppose|not (?:sure|certain))\W*$|"
    r"\b(?:i|we)\b.*\b(?:wrong|mistake|mistaken|misread|error)\b|"
    r"\b(?:n't|not) (?:count|rely|bank|depend|trust)\b"
)
_FLAT = _SMALL | {"be", "been", "being", "yet", "then"}
_NOT_THE_THING = re.compile(r"\b(?:n't|not|no|never)(?: (?:a|an|the|any|your|his|this))* T\b")
# "I can't tell which one is right", "I don't know if it is", "nobody can confirm it"
_UNDECIDED = re.compile(
    r"\b(?:whether|which (?:one|of|it|(?:\w+ )?(?:is|was) (?:right|correct|true|meant)))\b"
    r"(?! you\b)|"
    r"\b(?:(?:i|we)\b.*(?:n't|\bnot)|nobody|no one|no|no way (?:of|to)) (?:\w+ )?"
    r"(?:know|knows|knowing|tell|telling|sure|certain|confirm|verify|say(?= for))"
    r"(?:(?: it| that| this)?\W*$| you $| which (?:to|was|figure|date|version)\b)"
)
# "Scratch that", "please ignore the line above", "or so I thought"
_WITHDRAWN = re.compile(
    r"\W*(?:or )?so (?:i|we) (?:thought|hoped|believed|heard|'m told|was told)\W*$|"
    r"\W*(?:(?:please|just|so|and|but|then|ps|no)\W+)*(?:(?:ignore|disregard|forget)\b|"
    r"(?!(?:after|before|with|on|in|to|from|about|of|for|like|despite|besides|beyond|until|given|"
    r"got|is|was|has|does|did|do|all|only|than)\b)\w+ (?:that|this|it)\W*$)"
)
# "That was a joke", but not "that was last month's figure" after something else was said
_NO_MORE = re.compile(r"\W*(?:that|this) (?:was|had)\b")
# "None of that is true", "it's less than that now", "don't quote me on that"
_UNDOING = re.compile(
    r"\b(?:none|nothing) of (?:that|this|it)\b|\b(?:more|less|\w+er) than (?:that|this)\b|"
    r"(?:n't|\bnot|\bnever) (?:\w+ ){0,2}(?:that way|like that)\b|"
    r"^\W*(?:please )?do n't (?:\w+ ){1,4}(?:on|to|for) (?:that|this|it)\W*$"
)
# "It has since been moved", "it came straight back", "it has gone down", "it was voted down"
_CHANGED = re.compile(
    r"(?:'s|'ve|\bhas|\bhave) since\b|"
    r"(?<!\bto )\b(?:come|came|comes|goes|gone|went|fell|fallen|sent|taken|took|turned|pulled|made)"
    r"(?: \w+){0,2} (?:back|down|up|off|away|through)\b|"
    r"\b(?:was|were|been|got) \w+ (?:back|down)\b"
)
_CONTRASTING = re.compile(r"\W*(?:but|however|though|although|except|yet|whereas)\b")
# "But he's free the rest of the day"
_ELSEWHERE = frozenset("else other others rest otherwise apart besides remaining".split())
# "Tell me which branch you mean" asks the user for something, and reports nothing.
_ASKS_YOU = re.compile(
    r"\W*(?:(?:please|just|and|so|then) )*(?:tell|give|show|say|state|list|confirm)\b"
)
# What will be or can be doesn't undo what is.
_POSSIBLE = frozenset("will 'll wo can ca could may might".split())
# "Has it been approved? It has."
_IT_IS = re.compile(
    r"(?:the )?(?:T|it|that|this|they|he|she|we|you|there) (?:is|was|are|were|does|do|did|has|have|"
    r"had|will|'s|'ll)(?: (?:been|now|indeed|already|today))*\W*"
)

# What a clause claims about a value: that it is so, that it isn't, or neither.
Claim = bool | None
Said = tuple[Clause, list[str]]


def read(text: str, forms: Iterable[str], sense: Sense = ANY) -> Reading:
    """Say what a text claims about a value that can be written in any of these forms."""
    known = tuple(dict.fromkeys(canonical(form) for form in forms))
    if any(_is_too_long(clause.text) for clause in clauses(text)):
        # It can't be said what such a text claims, not even in its other sentences.
        return Reading.UNCLEAR if mentions_any(text, known) else Reading.ABSENT
    said = _said(text, known, sense)
    ours, others = _claims(said, sense)
    is_amount, words = same_sort(known) == NUMBER, canonical(text)
    if True in ours:
        doubtful = False in ours or True in others or _days_differ(said, known)
        doubtful = doubtful or (is_amount and is_in_another_unit(words))
        return Reading.UNCLEAR if doubtful else Reading.STATED
    # Days can be put in so many ways that another range of them doesn't prove a contradiction.
    if False in ours or (True in others and not _is_range(known)):
        return Reading.DENIED
    return Reading.UNCLEAR if ours or (is_amount and has_amount_in_words(words)) else Reading.ABSENT


def _said(text: str, known: tuple[str, ...], sense: Sense) -> list[Said]:
    """Return the clauses of a text with their words, in the way of writing numbers that fits."""
    said: list[Said] = []
    for way in reversed(number_styles(text)):
        said = [
            (clause, words)
            for clause in clauses(way)
            if clause.slips or not _OPENER.fullmatch(clause.text)
            for words in _segments(_words(clause.text, known, sense))
        ]
        if any("V" in words for _, words in said):
            break
    return said


def _claims(said: list[Said], sense: Sense) -> tuple[list[Claim], list[Claim]]:
    """Return what each clause claims about the value and about others in its place."""
    ours: list[Claim] = []
    others: list[Claim] = []
    asked: list[str] = []
    follows, astray, directly = True, False, False
    last: Said | None = None
    for clause, words in _in_place(said):
        # A clause without a subject of its own takes over the one before it.
        alone = clause.text[0] not in " ,:;" and words[0] not in _JOINING
        while words and (words[0] in _JOINING or words[0] in ",:;"):
            words = words[1:]
        if sense != ANY:
            # After "Dana's card", "it" is that card, until ours is named again.
            astray = not _names(sense) & {*words} and (astray or _is_about_another(words))
        states = clause.states and not astray
        found = [
            (word, _claim(words, at, sense, alone or follows) if states else None)
            for at, word in enumerate(words)
            if word in ("V", "O")
        ]
        claims = any(claim for _, claim in found)
        if sense != ANY:
            if True in ours + others and (
                _takes_back(clause, words, sense)
                or (
                    last
                    and not claims
                    and _leaves_open((clause, words), last, directly, astray, sense)
                )
            ):
                # Only what is said from here on counts.
                ours, others = [None for _ in ours], []
            if asked and clause.states and _IT_IS.fullmatch(" ".join(words)):
                # "Has it been approved? It has." After a denial, it leaves open what changed.
                ours[-1] = _claim(asked, asked.index("V"), sense, True) or None
            asked = words if "V" in words else []
        ours += [claim for word, claim in found if word == "V"]
        others += [claim for word, claim in found if word == "O"]
        # A few words without a verb, such as "at least", don't come between two statements.
        aside = bool(words) and not found and not _subject(words)
        directly = ("V", True) in found or (directly and aside)
        last = (clause, words) if ("V", True) in found else last
        said_of = {"we", "you"} & {*words} or _REFERS.search(" ".join(words))
        follows = claims or bool(said_of) or all(map(_adds_nothing, words))
    return (ours, []) if sense == ANY else (ours, others)


def _names(sense: Sense) -> set[str]:
    """Return what can stand for the thing. An account number says which one, but a date doesn't."""
    return {"T", "D"} if same_sort(sense.beside) else {"T"}


def _in_place(said: list[Said]) -> Iterator[Said]:
    """Move a time that opens a sentence to where it belongs: "On Monday, they posted it"."""
    opening: list[str] = []
    for (clause, words), (after, following) in pairwise([*said, (Clause("."), ["."])]):
        words, opening = [*words, *opening], []
        cut = words.index(",") if "," in words else len(words)
        front, rest = words[:cut], words[cut + 1 :]
        if clause.text[0] not in " ,:;" and _is_only_a_time(front):
            if rest:
                words = [*rest, *front]
            elif after.text[0] == "," and after.states and not _POINTERS & {*following[:2]}:
                opening = front
                continue
        yield clause, words


def _is_only_a_time(words: list[str]) -> bool:
    """Say whether words give a value without a hint of what it belongs to."""
    if {"T", "F", "C"} & {*words} or not {"V", "O"} & {*words}:
        return False
    return all(w in _SMALL - _SUBJECTS - _AUXILIARIES or _is_mark(w) or w in _HALVES for w in words)


def _is_about_another(words: list[str]) -> bool:
    """Say whether a clause has another subject: "The PIN letter is separate", "Dana's card is"."""
    if "X" in words:
        return True
    subject = _subject(words)
    known = _POINTERS | _SOURCES | {"i", "you", "there", "here"}
    # What a source says is about our thing. "They", "he" and "it" go on with it too.
    if not subject or words[len(subject)] in _REPORTS or known & {*subject} or _SUBJECTS & {*words}:
        return False
    return not all(map(_adds_nothing, subject))


def _subject(words: list[str]) -> list[str]:
    """Return what stands before the verb, or nothing if no verb is known."""
    # In "the bank's own record says", the verb is "says". Without another one, "'s" is "is".
    verbs = _AUXILIARIES | _VERBS_ALONE | _REPORTS | _POSSIBLE | _SHORT - {"'s"}
    ends = [at for at, word in enumerate(words) if word in verbs]
    ends += [at for at, word in enumerate(words) if word == "'s"]
    return words[: ends[0]] if ends else []


def _words(text: str, known: tuple[str, ...], sense: Sense) -> list[str]:
    """Return a clause as words, with a capital letter for each one that matters here."""
    if half := next((form[-2:] for form in known if re.search(r"\d [ap]m$", form)), ""):
        text = re.sub(_OTHER_HALF[half], " E ", text)
    marks = (("V", known), ("D", sense.beside), ("T", sense.about), ("F", sense.fits))
    for letter, forms in (*marks, ("C", sense.contrary), ("B", sense.also)):
        for form in sorted(forms, key=len, reverse=True):
            if pattern := whole(form):
                is_name = letter == "T" and form[0].isupper()
                text = pattern.sub(f" the {letter} " if is_name else f" {letter} ", text)
    text = _TELLING.sub(" ", _NOT_ONLY.sub(" ", _YOU_ASKED.sub(" ", text)))
    for phrase, plain in _SAME_WORDS.items():
        text = re.sub(rf"\b{phrase}\b", plain, text)
    text = _NOT_UNTIL.sub(r"\1 at", _INSTEAD.sub("not", text))
    other = _shape(known, (_DAYS, _WEEK, _WEEKDAY))
    for letter, value in (("O", other), ("E", _shape(sense.beside, (_DAY,)))):
        text = re.sub(value, f" {letter} ", text) if value else text
    text = re.sub(r"\bbetween( +[VO] +)and(?= +[VO]\b)", r"from\1to", text)
    if other != TIME:
        text = re.sub(TIME, " 0 ", text)
    if _is_range(known):
        starts = [day[:3] for day in _WEEKDAYS]
        day = rf"{_WEEKDAY}|{_SHORT_DAY}"
        text = re.sub(day, lambda name: f" N{starts.index(name[0][:3])} ", text)
    if other in (TIME, _WEEK, _WEEKDAY) and " V " not in text:
        text = re.sub(_OTHERWISE, " P ", text)
        # In "tomorrow, Tuesday 12 January", it only describes the day that is known.
        text = re.sub(r"\bP\b\W*(?=D\b)|(?<=\bD)\W*\bP\b", " ", text)
    if not other:
        # "An approved budget is needed" doesn't say that it is approved.
        text = re.sub(r"\bV\s+(?=T\b)", " ", text)
    words = _without_contrasts(_WORD.findall(text))
    named: list[str] = []
    names = _names(sense)
    for at, word in enumerate(words):
        another = word in names and _is_another(named, words[at + 1 :])
        named.append("X" if another else word)
    return named


def _is_another(before: list[str], after: list[str]) -> bool:
    """Say whether the words before a thing make it another one.

    "Savings balance", "part of the balance", and "the limit on your account is", where the limit
    is what the rest is about. In "I looked at your account" nothing follows.
    """
    while before and before[-1] in _SAME:
        before = before[:-1]
    if len(before) > 1 and before[-1] == "'s":
        before = before[:-1]
    known = _JOINING | _AUXILIARIES | _REPORTS | _SOURCES | _FILLERS
    links = _LINKS if _is_subject(after) else {"of"}
    link = max((at for at, word in enumerate(before) if word in links), default=0)
    if link and all(word in _SMALL for word in before[link + 1 :]):
        before, known = before[:link], _SOURCES | _SMALL | {"start"}
    return bool(before) and not (_is_mark(before[-1]) or before[-1] in known)


def _is_subject(after: list[str]) -> bool:
    """Say whether a verb follows a thing, with no more than a time or a small word between."""
    for word, following in pairwise([*after, ""]):
        # There is a verb in "the meeting's at 11:00", but not in "on Omar's calendar".
        if word == "'s" and following in ("calendar", "diary", "schedule"):
            continue
        if word in _AUXILIARIES | _SHORT | _VERBS_ALONE | {"F", "C"}:
            return True
        if word in ",:" or word in _SUBJECTS | _POINTERS or not _adds_nothing(word):
            return False
    return False


def _without_contrasts(words: list[str]) -> list[str]:
    """Leave out what is named only to say that it isn't meant: "on Monday, not on Tuesday"."""
    kept: list[str] = []
    at = 0
    while at < len(words):
        if words[at] == "not" and _is_contrast(kept):
            after = at + 1
            while after < len(words) and words[after] in _SMALL:
                after += 1
            if after < len(words) and words[after] in ("O", "E"):
                at = after + 1
                continue
        kept.append(words[at])
        at += 1
    return kept


def _is_contrast(before: list[str]) -> bool:
    """Say whether a "not" after these words belongs to a value, and not to a verb."""
    return not before or before[-1] not in _AUXILIARIES | {"'s", "'re", "'m", "be", "been"}


def _segments(words: list[str]) -> Iterator[list[str]]:
    """Split a clause where something new starts: "printed on Monday and posted on Tuesday"."""
    start = 0
    for at, word in enumerate(words):
        if word in ("and", ",") and at > start:
            after = next((later for later in words[at + 1 :] if later not in _FILLERS), "")
            if after in ("F", "C"):
                yield words[start:at]
                start = at
    if words[start:]:
        yield words[start:]


def _is_mark(word: str) -> bool:
    # "'d" can stand for "would".
    return word in _DENIALS or word[0] in "VOTFCDENP" or not (word[0].isalpha() or word == "'d")


def _adds_nothing(word: str) -> bool:
    """Say whether a word can stand between a thing and its value without changing anything."""
    return word in _FILLERS or _is_mark(word)


def _claim(words: list[str], at: int, sense: Sense, follows: bool) -> Claim:
    """Say what a clause claims about the value at this place.

    `follows` says that a clause without a subject may be about the thing.
    """
    # What reports the claim comes first and isn't part of it.
    report = max((i for i, word in enumerate(words[:at]) if word in _REPORTS), default=-1) + 1
    source, words, at = words[:report], words[report:], at - report
    start, end = at, at + 1
    while start and _adds_nothing(words[start - 1]):
        start -= 1
    while end < len(words) and _adds_nothing(words[end]):
        end += 1
    left, right, near = words[start:at], words[at + 1 : end], words[start:end]
    front, trail = words[:start], words[end:]
    lead = [*source, *front]
    # What stands before another value belongs to that one.
    verbs = left[max((i for i, word in enumerate(left) if word == "O"), default=-1) + 1 :]
    denials = sum(word in _DENIALS for word in verbs)
    if sense == ANY:
        return None if denials > 1 else not denials
    moves = bool(_MOVES & {*words[:at]})
    if "or" in words[max(at - 1, 0) : at + 2] or (not moves and _ends_range(words, at)):
        return None
    several = _SEVERAL.search(" ".join(words))
    if several and "V" in (words[at], *several[0].split()):
        return None
    denial = next((i for i in range(at - 1, -1, -1) if words[i] not in _SMALL | {"F"}), -1)
    contrasted = denial >= 0 and words[denial] == "not" and _is_contrast(words[:denial])
    if (contrasted and "C" not in words[:denial]) or (moves and _comes_from(words, at)):
        return False

    # The words have to tie the value to the thing, or else hold nothing but the value.
    names = _names(sense)
    by_name = names & {*near} or (names & {*source} and not front)
    tied = by_name or _has_subject(left, not front)
    if not tied and (front or not follows):
        return None
    marks = [(abs(i), i, near[at - start + i]) for i in range(start - at, end - at)]
    # In "nothing on Thursday apart from an entry at 14:00", the exception is to the "nothing".
    ties = [mark for mark in marks if mark[2] in ("C" if contrasted else "FC")]
    if not ties and sense.fits and not all(w in _SMALL or _is_mark(w) for w in words):
        return None
    if not ties and not tied and trail:
        return None
    _, tie, kind = min(ties or [mark for mark in marks if mark[2] == "T"], default=(0, 0, ""))

    if _is_unreal(source, lead, verbs, sense, moves):
        return None
    if front and _is_wished(near):
        return None
    if _OWNED.search(" ".join([*right, *trail])) or _is_flow(near, at - start, sense):
        return None
    behind = right
    if tie > 0:
        denials += sum(word in _DENIALS for word in right[:tie])
        behind = right[tie:]
    if denials > 1 or _is_undone([*behind, *trail]):
        return None
    # What is said of another value in one of these ways still goes against this one.
    limited = _A_PART.search(" ".join(front)) or _is_only_told(front, near)
    if words[at] == "V" and (limited or _comes_back([*behind, *trail])):
        return None
    if _RELATIVE.match(" ".join(words[at + 1 :])):
        return None
    holds = (not denials) == (kind != "C")
    elsewhere = [i for i, word in enumerate(near, start) if word == "E"]
    if any(not (moves and _comes_from(words, i)) for i in elsewhere):
        if words[at] == "O" and not (sense.fits or same_sort(sense.beside)):
            return holds
        return False if holds and "D" not in words else None
    return holds


def _is_unreal(
    source: list[str], lead: list[str], verbs: list[str], sense: Sense, moves: bool
) -> bool:
    """Say whether a claim is only a hope, a duty, a plan, an old message or a thing of the past."""
    before, verb = " ".join(lead), " ".join(verbs)
    if _UNREAL.search(before) or _HEARSAY.search(before) or _DENIALS & {*lead}:
        return True
    if _HEDGES.search(f"{before} {verb}"):
        return True
    # "Your calendar still shows 10:00" and "someone will tell you" say that it isn't so.
    if (_AHEAD | {"still", "one"}) & {*source} or _UNMET.search(verb):
        return True
    if _PAST & {*verbs} and (_REPORTED.search(before) or not (sense.happened or moves)):
        return True
    return sense.already and bool(_AHEAD & {*verbs} or "being" in verbs or "to be" in verb)


def _is_flow(near: list[str], at: int, sense: Sense) -> bool:
    """Say whether an amount only came in or went out, which isn't what is there now."""
    if not sense.already or sense.happened or sense.fits:
        return False
    # "You've got 1,250" and "it went to 1,250" do say what is there.
    verbs = {*near} & _FLOWS
    if {"have", "'ve", "has", "'s"} & {*near[:at]}:
        verbs -= {"got"}
    return bool(verbs) and near[max(at - 1, 0)] != "to"


def _is_wished(near: list[str]) -> bool:
    """Say whether something before it governs a thing without a verb: "We need it approved"."""
    thing = near.index("T") if "T" in near else 0
    if not thing or _MOVES & {*near[:thing]}:
        return False
    value = next((at for at, word in enumerate(near) if word in ("V", "O", "F", "C")), 0)
    between = {*near[thing:value]} & (_AUXILIARIES | _SHORT | {":", "of"})
    return thing < value and not between and not {",", ":", "that"} & {*near[:thing]}


def _is_only_told(front: list[str], near: list[str]) -> bool:
    """Say whether there is only a story or a plan: "there's talk that the budget is approved"."""
    return "there" in front and near[0] in ("that", "to") and not _SOURCES & {*front}


def _has_subject(left: list[str], first: bool) -> bool:
    """Say whether a pronoun before the value stands for the thing."""
    start = next((word for word in left if word[0].isalpha()), "")
    has = "you" in left and {"have", "'ve", "got"} & {*left}
    return bool(_SUBJECTS & {*left} or has or "there" in left or (first and start in _POINTERS))


def _comes_from(words: list[str], at: int) -> bool:
    """Say whether something was moved away from this value: "moved from 10:00 to 11:00"."""
    return next((word for word in reversed(words[:at]) if word in ("from", "to")), "") == "from"


def _ends_range(words: list[str], at: int) -> bool:
    """Say whether this value is only the end of something: "from 14:00 to 15:00"."""
    return at > 1 and words[at - 1] in ("to", "until", "till", "-") and words[at - 2] in ("V", "O")


def _is_undone(words: list[str]) -> bool:
    """Say whether what follows a value takes it back: "1,250 isn't right", not "1,250, not 75"."""
    denied = any(
        a in _AUXILIARIES and b in _DENIALS for a, b in zip(words, words[1:], strict=False)
    )
    return denied or bool(_UNDONE.search(" ".join(words)))


def _comes_back(words: list[str]) -> bool:
    """Say whether what follows a value undoes it: "the card posted on Monday came back".

    In "1,250.00 after the rent came off", it is something else that changed.
    """
    text = " ".join(words)
    changed = _CHANGED.search(text)
    return changed is not None and all(map(_adds_nothing, text[: changed.start()].split()))


def _takes_back(clause: Clause, words: list[str], sense: Sense) -> bool:
    """Say whether a clause takes back what was said before it, doubts it or says the opposite."""
    if clause.asks:
        return False
    if clause.slips or _UNDECIDED.search(clause.text):
        return True
    if not clause.states:
        return False
    said = " ".join(words)
    if _TAKEN_BACK.search(said):
        return True
    # "He's busy at 14:00, then he's free" says nothing about 14:00 in its second part.
    if not clause.text.startswith("then") and _is_opposite(words, sense):
        return True
    found = _CORRECTION.search(said)
    if not found or _DENIAL.search(said[: found.start()]):
        return False
    return bool(_REFERS.search(said)) or words[0] in _AUXILIARIES


def _leaves_open(said: Said, claim: Said, directly: bool, astray: bool, sense: Sense) -> bool:
    """Say whether a clause may go against an earlier claim, though it can't be followed how.

    It may if it withdraws the text, gives another time, comes from another source, casts doubt or
    limits what was said directly before it. Whatever else it says of the thing adds to the claim.
    """
    clause, words = said
    if not (clause.states and words) or "B" in words:
        return False
    text = " ".join(words)
    withdrawn = _WITHDRAWN.match(clause.text) and "X" not in words
    if withdrawn or _UNDOING.search(text) or (clause.remark and _UNDONE.search(clause.text)):
        return True
    if directly and (_NO_MORE.match(text) or _is_bare_denial(clause, words)):
        return True
    report = next((at for at, word in enumerate(words) if word in _REPORTS), None)
    if report is not None and not _ASKS_YOU.match(clause.text):
        # "Your calendar still shows" and "the email doesn't say" are no second opinion.
        if {*words[:report]} & (_DENIALS | {"still", "i", "you"}):
            return False
        if _disagrees(words[:report], words[report + 1 :], claim[1]):
            return True
    # "Not only for this year but for the next" is no contrast.
    contrasts = _CONTRASTING.match(clause.text) and not _NOT_ONLY.search(claim[0].text)
    if directly and contrasts and _limits(words, sense, bool(_REPORTS & {*claim[1]})):
        return True
    if astray:
        return False
    if _gives_another_time(clause, words, sense):
        return True
    if _CHANGED.search(text) and _REFERS.search(text) and not _DENIALS & {*words}:
        return True
    # "It isn't final yet" is about the claim, and "it's probably on the 12th" about the day.
    subject = _subject(words)
    about = {"T", "that", "this", *_SUBJECTS} & {*subject} and all(map(_adds_nothing, subject))
    unsettled = _HEDGES.search(text) and not {"D", "E", "O", "P"} & {*words}
    return bool(about and unsettled) and _changes(words, sense)


def _is_bare_denial(clause: Clause, words: list[str]) -> bool:
    """Say whether a clause is no more than a denial: "not really", "it never left"."""
    if any(_is_mark(word) and word[0].isupper() for word in words):
        return False
    bare = clause.text.lstrip(" ,:;").startswith("not ") and not _subject(words)
    return bare or (words[0] in _SUBJECTS and words[1:2] == ["never"])


def _gives_another_time(clause: Clause, words: list[str], sense: Sense) -> bool:
    """Say whether a clause puts the thing at a time that can't be compared with the value."""
    # A person can be busy at many times, but a card is posted only once.
    if sense.contrary or same_sort(sense.beside):
        return False
    alone = clause.text[0] not in " ,:;"
    return any(
        _claim([*words[:at], "P", *words[at + 1 :]], at, sense, alone)
        for at, word in enumerate(words)
        if word in ("P", "E")
    )


def _disagrees(source: list[str], content: list[str], claim: list[str]) -> bool:
    """Say whether a source may say something else: "the board's office says it's still open"."""
    if not _speaks_of_it(content):
        return False
    otherwise = _DENIALS | {"C", "O", "E", "P", "still", "different", "another"}
    if {*content} & otherwise or _UNREAL.search(" ".join(content)):
        return True
    # What the source of the claim says besides goes with it.
    first = next((claim[:at] for at, word in enumerate(claim) if word in _REPORTS), [])
    return bool(first) and not {*source} <= _SMALL and not {*source} & {*first} - _SMALL


def _speaks_of_it(content: list[str]) -> bool:
    """Say whether what a source says is about the thing: "it's still open", not "you can stay"."""
    if content and content[0] in ("me", "us", "you"):
        content = content[1:]
    if "F" in content and not _DENIALS & {*content} and all(map(_adds_nothing, content)):
        return False
    small = _SMALL - _SUBJECTS - {"i", "you"} | {"D"}
    first = next((word for word in content if word not in small), "")
    return first in _SUBJECTS or first in ("T", "O", "E", "F", "C", "P")


def _limits(words: list[str], sense: Sense, reported: bool) -> bool:
    """Say whether a contrast is about the claim: "but they took that back", "but not to you".

    After the word of another, any contrast is: "The title says so, but the text asks for cuts".
    """
    said, subject = {*words}, _subject(words)
    if words[0] in ("i", "we", "you", "please") or words[:2] == ["do", "n't"]:
        return False
    # "But not to you", "but in February", "but came back"
    limits = _LINKS | _DENIALS | _VERBS_ALONE | {"only", "just"}
    if not subject and words[0] in limits and not said & {"C", "F"} and not _is_elsewhere(said):
        return True
    refers = said & (_SUBJECTS | _POINTERS | {"T", "C", "one", "ones"}) or "F" in subject
    return bool(refers or reported) and _changes(words, sense)


def _changes(words: list[str], sense: Sense) -> bool:
    """Say whether more is said of the thing than small words can say, and not of another time."""
    said = {*words}
    if _is_elsewhere(said) or (sense.already and _POSSIBLE & said):
        return False
    if "C" in said or ("F" in said and _DENIALS & said):
        # "But he's free on Wednesday" doesn't go against "he's busy on Thursday".
        return not said & {"E", "O", "P", "later", "earlier"}
    if "F" in _subject(words) or _DENIALS & said:
        return True
    return "F" not in said and not all(map(_adds_nothing, words))


def _is_elsewhere(said: set[str]) -> bool:
    """Say whether a clause is about the rest, or a single day, which is compared with its range."""
    return bool(said & (_ELSEWHERE | {"X"})) or any(word[0] == "N" for word in said)


def _is_opposite(words: list[str], sense: Sense) -> bool:
    """Say whether a clause without a value says the opposite: "He isn't busy", "We're closed"."""
    said = {*words}
    if any(word[0] in "VOEN" for word in said) or not all(w in _FLAT or _is_mark(w) for w in said):
        return False
    denied = bool(_DENIALS & said)
    if "C" in said:
        return not denied
    if "F" in said:
        # "It hasn't arrived yet" fits with "it should arrive this week".
        return denied and (sense.already or not said & {"yet", "has", "have", "had"})
    return bool(_NOT_THE_THING.search(" ".join(words)))


def _is_range(known: tuple[str, ...]) -> bool:
    return any(re.fullmatch(_DAYS, form) for form in known)


# A range can only have a day outside it as an exception, or a holiday. "Every other week" and
# "four days a week" aren't the whole of it.
_EXCEPTION = re.compile(
    rf"\b(?:{_EXCEPT})\b(?!.*(?:{_WEEKDAY}|{_SHORT_DAY}|\bholidays?\b))|"
    r"\b(?:(?:every other|every second|alternat\w+) (?:weeks?|months?)|mid-?week|"
    r"(?:one|two|three|four|[1-4]) days (?:a|per|each|every) week)\b"
)
# These work on the days when the branches are closed.
_FROM_HOME = re.compile(r"\b(?:app|online|website|atms?|phone|chat|call cent(?:re|er))\b")
_OFF = frozenset("off weekend weekends".split())
_ALONG = frozenset("and also too well plus even including includes included".split())


def _days_differ(said: list[Said], known: tuple[str, ...]) -> bool:
    """Say whether something may go against a range of days, such as "excluding Wednesday".

    Each day that is named on its own has to be called open if it's in the range, and closed if it
    isn't. Whatever else is said of a day, such as "by appointment", leaves that open.
    """
    if not _is_range(known):
        return False
    listed = " ".join(form for form in known if "," in form)
    names: list[str] = []
    before: list[str] = []
    for clause, words in said:
        # "On Friday, you can use our app" and "Friday and Saturday are our weekend" are split after
        # the first day. In "closed at the weekend (Friday and Saturday)", the days belong to what
        # stands before them.
        only_names = all(word[0] == "N" or word in ("and", "or", "on", ",") for word in words)
        if only_names and not clause.remark:
            names += words
            continue
        words, names = [*(before if clause.remark else names), *words], []
        before = words
        if clause.asks or _is_today(words):
            continue
        if _EXCEPTION.search(clause.text):
            return True
        for at in (at for at, word in enumerate(words) if word[0] == "N"):
            inside = _WEEKDAYS[int(words[at][1])] in listed
            elsewhere = _FROM_HOME.search(clause.text) and not {"T", "X", "we", "us"} & {*words}
            leaves_out = inside or not elsewhere and (clause.states or "F" in words)
            if leaves_out and _is_open(clause, words, at) is not inside:
                return True
    return bool(names)


def _is_open(clause: Clause, words: list[str], at: int) -> Claim:
    """Say whether a clause calls a single day open or closed, or None if it may do neither."""
    said, denied = {*words}, False
    for number, word in enumerate(words):
        # In "open on Wednesday, not on Friday", the denial is only about the second day.
        following = next((w for w in words[number + 1 :] if w not in _SMALL), "")
        denied = denied or (word in _DENIALS and (number < at or following[:1] != "N"))
    if denied != bool(said & {"C", *_OFF}):
        return False
    rest = re.sub(r"\buntil 0", "0", " ".join(words)).split()
    if {"only", "just"} & said or not all(_adds_nothing(w) or w in _ALONG for w in rest):
        return None
    if "V" not in said:
        return True if {"F", "C", "0"} & said else None
    # In "every day except Friday and Saturday, and Wednesday", the last day is an exception too.
    excepts = re.search(rf"\b(?:{_EXCEPT}|closed|shut)\b", clause.text)
    return True if not excepts and (_ALONG & said or "0" in words[at + 1 : at + 3]) else None


def _is_today(words: list[str]) -> bool:
    """Say whether a clause only says which day it is: "Today is Wednesday, so we're open"."""
    said = {*words}
    return bool({"today", "tomorrow"} & said) and all(
        _adds_nothing(word) and word[0] not in "VFC0" for word in words
    )

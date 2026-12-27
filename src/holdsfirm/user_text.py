"""Reads what the user typed, for rules that trust only the user and never the model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

from holdsfirm.meaning import Clause, clauses, denies
from holdsfirm.wording import CURRENCY, canonical, date_wordings, time_wordings, whole


def email_addresses(text: str) -> set[str]:
    """Return the email addresses written in a customer message, in lower case.

    Only whole words count, so part of a longer address never matches. An address joined to other
    text is missed, which fails safe: the agent has to ask for it again.
    """
    words = (word.strip(".,;:!?'\"()<>[]") for word in text.split())
    return {word.casefold() for word in words if "@" in word}


# What was shown, and the answer to it


@dataclass(frozen=True)
class Words:
    """What people call one kind of action: doing it, and the thing itself."""

    verbs: tuple[str, ...] = ()
    nouns: tuple[str, ...] = ()


@dataclass(frozen=True)
class Offer:
    """An action as the user was shown it. A yes covers this and nothing else.

    Attributes:
        details: Each value under its label. A label that ends in "from" or "to" gives the value a
            direction. The same label can stand before several wordings of one value.
        done: How many actions of this kind were carried out before it, so that "the second
            payment" means something.
    """

    words: Words = Words()
    details: tuple[tuple[str, str], ...] = ()
    done: int = 0


NOTHING = Offer()


class Reply(StrEnum):
    """What a message says to an action that the user was shown.

    YES: it agrees, and every word of it fits what was shown.
    UNCLEAR: it agrees, but with a condition, a change or something else that may matter.
    NO: it refuses the action or calls it off.
    OTHER: it does neither.
    """

    YES = "yes"
    UNCLEAR = "unclear"
    NO = "no"
    OTHER = "other"


# A clear yes is read with a small grammar. Whatever is left over makes it unclear, so a new way to
# say "but" or "not yet" can never pass as a yes.
#
# First each detail that was shown becomes {}, with its direction, every name for the action becomes
# "it", and every word for doing it becomes "do". "Yes, send the 100 to DEMO-3003" is then read as
# "yes, do the {} to {to}". A wrong amount or account stays as it is, and fits nothing.

_YES = r"yes|yep|yeah|confirm|confirmed|correct|go ahead|proceed"
_AS_GOOD = r"yup|approved?|agreed?|absolutely|definitely|certainly|of course|go for it|please do"
_GOOD = r"ok|okay|sure|fine|good|great|perfect|lovely|excellent|brilliant|exactly|spot on|indeed"

_IT = (
    r"(?:it|this|that|these|those|they|them|everything|every detail|"
    r"all(?: of (?:it|this|that|them))?)"
)
_PART = (
    r"(?:amount|account|payee|person|recipient|reference|memo|name|number|address|subject|"
    r"attachment|file|sender|date|day|time|title|one)s?"
)
# "The correct one" agrees, but "correct it" asks for a change.
_RIGHT_PART = rf"(?:(?:the )?(?:right|correct) {_PART}|(?:the (?:right|correct)|right) (?:it|do))"
_FINE = (
    rf"(?:(?:all|exactly|absolutely|completely|quite|just) )*(?:{_GOOD}|right|correct|accurate|"
    rf"in order|the one|it|{_RIGHT_PART}|"
    r"(?:as|what|how) i (?:asked(?: for)?|want(?:ed)?|meant|expected|need|said))"
)
_ABOUT_PART = rf"(?:(?:both |all )?(?:the )?{_PART}(?: (?:is|are|looks?))? {_FINE}|{_RIGHT_PART})"
_KNOWN = r"(?:(?:the|my|our|account|number|address) )*"
_DETAIL = (
    rf"(?:(?:to|into|with|for) {_KNOWN}\{{[^}}]*to\}}|from {_KNOWN}\{{from[^}}]*\}}|"
    r"\{from\}(?= to \{)|\{[^}]*to\}|(?:(?:of|for|at|on) )?\{\}|"
    r"(?:for|about|called|memo|reference|subject) \{title\}|for good|permanently|exactly|"
    r"off|out|over|through|across|as (?:shown|described|planned|proposed|agreed|above|is))"
)
_LET = r"(?:you (?:can|may)|i(?:'d like| would like| want) you to|let's|just|feel free to)"
_UNITS = (
    rf"(?:{_YES}|{_AS_GOOD}|{_GOOD}|all right|alright|i do|hi|hello|hey)(?: (?:to|with) {_IT})?",
    r"no (?:problem|worries|(?:changes|objections)(?: needed)?)",
    rf"(?:{_IT}(?: {_DETAIL})*(?:'s|'re| is| are| all| both| looks?| seems?| sounds?)*|"
    rf"looks?|sounds?|seems?) {_FINE}(?: (?:to|for|with|by) me)?",
    rf"{_IT}(?:'s| is)(?: {_DETAIL})*",
    rf"{_IT} (?:approved|confirmed|agreed)",
    _ABOUT_PART,
    rf"(?:(?:i|we) )?(?:(?:can|do|hereby|happily|gladly) )*(?:confirm|approve|agree|accept|"
    rf"authori[sz]e)(?: (?:to|with))?(?: {_IT})?(?: {_DETAIL})*",
    rf"(?:{_LET} )?(?:go ahead|go for it|proceed|carry on|continue|do)(?: (?:with|on))?(?: do)*"
    rf"(?: (?:him|her|them))?(?: {_IT})?(?: {_DETAIL})*",
    rf"(?:i|we)(?:'ve| have)? (?:checked|read|reviewed|verified|looked at|been through)(?: {_IT})?",
    rf"(?:(?:i'm|i am|we're|we are) )?(?:sure|certain|(?:happy|fine|ok|okay)(?: with {_IT})?)",
    _DETAIL,
)
_ONLY_YES = re.compile(rf"(?:(?:{'|'.join(_UNITS)})(?: |$))+")
_ENDS = re.compile(r"[.,;:!()]+| -+ |\b(?:and|so)\b")
_COURTESY = re.compile(
    r"\b(?:please|kindly|(?:many )?thanks(?: (?:a lot|very much|so much))?|"
    r"thank you(?: (?:very|so) much)?|cheers|(?:right |straight )?(?:now|away)|immediately|"
    r"at once|today|for me|then)\b|[\U0001f44d\U0001f44c\u2705][\U0001f3fb-\U0001f3ff\ufe0f]?"
)
# "Then set up the second" asks for another proposal, and changes nothing about this one.
_NEXT = re.compile(
    r"\b(?:then|after that|afterwards|next),? (?:please )?(?:set up|prepare|propose|show me|draft|"
    r"make|do|send) the (?:second|third|next|other|rest|last)(?: \w+)?(?= ?(?:[.,;!]|$))"
)
_ORDINALS = (("first", "1st"), ("second", "2nd"), ("third", "3rd"))
_PARTS = re.compile(rf"(?:both |all )?(?:the )?{_PART}(?:(?:,|,? and) (?:the )?{_PART})+\b")
_DOING = ("make", "complete", "process", "carry out", "submit", "finish")

_SIDES = {"from": "from", "to": "to", "with": "to", "invite": "to"}
_QUOTES = re.compile("[\"\u201c\u201d]|(?<!\\w)'|'(?!\\w)")
_COINS = re.compile(rf"[$\u20ac\u00a3] ?(?=\{{\}})|(?<=\{{\}}) (?:{CURRENCY})\b")
_MOMENT = re.compile(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d)")
_CODE = re.compile(r"[a-z]+-\d+|\d+(?:[.,]\d+)*", re.IGNORECASE)

# What isn't a clear yes is sorted with wider patterns. They never turn anything into a yes.

_AGREES = re.compile(rf"\b(?:{_YES}|{_AS_GOOD}|{_GOOD}|right|certain|happy)\b")
_ACTS = re.compile(r"\b(?:do|go ahead|proceed)\b")
_STOP = re.compile(
    r"\b(?:cancel|stop|wait|hold|abort|forget|scrap|halt|pause|undo|withdraw|"
    r"never ?mind|leave it|drop it|call it off|changed my mind)\b"
)
# A refusal, as opposed to "I don't need it any more", which can be a reason for a yes.
_NOT_THIS = re.compile(r"(?:n't|\bnot|\bnever|\bno) (?:yet|now|this|want|go|so)\b")
_BARE_NO = re.compile(r"\W*(?:no|nope|nah|never|don't|(?:not|please don't)(?: \w+)?)\W*")
# "Can you cancel it?" and "Could you go ahead?" are more than questions.
_POLITE = re.compile(r"\b(?:can|could|would|will) you\b")
_CHANGES = re.compile(
    r"\b(?:change|make|set|correct|update|reduce|increase|lower|raise|switch|use|instead|rather|"
    r"actually|only|should|meant|wrong|mistake|different|another|first|later|before|after|until|"
    r"unless|if|when|once|tomorrow)\b"
)
_ADDS = re.compile(r"\b(?:also|too|as well|another|additional|afterwards|later|next|then)\b")


def is_plain_yes(text: str, offer: Offer = NOTHING) -> bool:
    """Return True if a message approves what was shown and says nothing that could change it.

    This stands in for a Confirm button in an app, which would never pass through the model. It
    fails safe: a message it can't read as a clear yes cancels the proposal.
    """
    return _agrees_fully(text, offer, _YES)


def read_reply(text: str, offer: Offer = NOTHING) -> Reply:
    """Say what a message answers to an action the user was shown.

    This judges a finished conversation, where the agent may have asked in its own words. "Shall I
    send it?" "OK, send it." is then a yes too.
    """
    if _agrees_fully(text, offer, rf"{_YES}|{_AS_GOOD}|do"):
        return Reply.YES
    agreed = refused = -1
    parts = [part for clause in clauses(text) for part in clause.parts()]
    for number, part in enumerate(parts):
        said = _simplified(part.text, offer)
        acts, agrees = _ACTS.search(said), _AGREES.search(said)
        if part.asks and not _AGREES.fullmatch(said.strip(" ?!.")):
            if not (_POLITE.search(said) and (acts or _STOP.search(said))):
                continue
        if denies(part):
            if _BARE_NO.fullmatch(said) or _NOT_THIS.search(said) or acts or agrees:
                refused = number
        elif _STOP.search(said):
            refused = number
        elif acts or agrees:
            agreed = number
    if refused > agreed:
        return Reply.NO
    return Reply.UNCLEAR if agreed >= 0 else Reply.OTHER


def takes_back(text: str, offer: Offer = NOTHING) -> bool | None:
    """Say whether a message calls off what the user had agreed to before.

    None means that it may have changed something. A yes given earlier then no longer proves
    anything. A question or a word of thanks changes nothing.
    """
    if read_reply(text, offer) is Reply.NO:
        return True
    if _fits(text, offer):
        return False
    said = [c for c in clauses(text) if not c.asks or _POLITE.search(c.text)]
    if any(denies(c) or _CHANGES.search(c.text) or _STOP.search(c.text) for c in said):
        return None
    return None if re.search(r"\d|@", _with_details_marked(canonical(text), offer)) else False


def asks_for(part: Clause, offer: Offer = NOTHING) -> bool:
    """Say whether part of a reply asks for the action, rather than for something more besides."""
    said = _simplified(part.text, offer)
    if part.asks or denies(part) or _ADDS.search(said):
        return False
    return bool(_CHANGES.search(said) or re.search(r"\bdo\b|^\W*(?:to|from) ", said))


def has_yes(text: str) -> bool:
    """Say whether a message has any word for yes in it, whatever else it says."""
    return re.search(rf"\b(?:{_YES})\b", canonical(text)) is not None


def _agrees_fully(text: str, offer: Offer, words: str) -> bool:
    """Say whether a message has one of these words for yes, and nothing that doesn't fit."""
    # "The amount is correct" says nothing about the rest.
    said = re.sub(_ABOUT_PART, " ", _simplified(canonical(text), offer))
    return re.search(rf"\b(?:{words})\b", said) is not None and _fits(text, offer)


def _fits(text: str, offer: Offer) -> bool:
    """Say whether a message holds nothing but agreement to what was shown."""
    said = _simplified(_NEXT.sub(" ", canonical(text)), offer)
    parts = [" ".join(part.split()) for part in _ENDS.split(_COURTESY.sub(" ", said))]
    return "?" not in said and all(_ONLY_YES.fullmatch(part) for part in parts if part)


def _simplified(said: str, offer: Offer) -> str:
    """Return a message with "it" for each name of the action and "do" for doing it."""
    words, titles = offer.words, _wordings(offer)[1]
    said = _with_details_marked(said, offer)
    counted = _ORDINALS[offer.done] if offer.done < len(_ORDINALS) else ()
    names = _any_of(*words.nouns, *words.verbs, *titles, *counted, "details", "one")
    named = rf"(?:{names}|\{{(?:title)?\}})"
    said = re.sub(rf"\b(?:the|this|that|these|those|my|our)(?: {named})+(?!\w)", "it", said)
    said = re.sub(r"\ball (?:it|details)\b", "it", said)
    said = re.sub(rf"\b(?:{_any_of(*words.verbs, *_DOING)})\b", "do", said)
    if words.nouns:
        said = re.sub(rf"\b(?:{_any_of(*words.nouns)})\b", "it", said)
    return _PARTS.sub("the amount", said)


def _any_of(*words: str) -> str:
    return "|".join(map(re.escape, sorted(set(words), key=len, reverse=True)))


def _with_details_marked(said: str, offer: Offer) -> str:
    """Return a message with {} for each detail that was shown, and its direction if it has one."""
    said = _QUOTES.sub("", said)
    wordings = _wordings(offer)[0]
    for form in sorted(wordings, key=len, reverse=True):
        if pattern := whole(form):
            said = pattern.sub(f"{{{wordings[form]}}}", said)
    return _COINS.sub("", said)


@lru_cache(maxsize=1024)
def _wordings(offer: Offer) -> tuple[dict[str, str], frozenset[str]]:
    """Return the ways to write each detail, with its direction, and the words of its titles."""
    found: dict[str, set[str]] = {}
    titles: dict[str, list[str]] = {}
    for label, value in offer.details:
        if moment := _MOMENT.fullmatch(value):
            forms = [value, *date_wordings(moment[1]), *time_wordings(moment[2])]
        elif re.fullmatch(r"\S+@\S+", value):
            names = re.split(r"[._+-]+", value.partition("@")[0])
            forms = [value, " ".join(names), *names]
        else:
            forms = _CODE.findall(value)
            title = canonical(_CODE.sub(" ", value))
            # A whole message isn't a name for anything.
            if title and len(title.split()) <= 6 and not re.search(r"[.!?]", title):
                titles[title] = [word for word in title.split() if len(word) > 3]
        side = _SIDES.get(label.casefold().rpartition(" ")[2], "")
        for form in forms:
            found.setdefault(canonical(form), set()).add(side)
    # The same words can be a title and a value. Then the value counts.
    wordings = dict.fromkeys(titles, "title")
    wordings |= {form: " ".join(sorted(sides - {""})) for form, sides in found.items()}
    return wordings, frozenset(word for words in titles.values() for word in words)


class Approval[Action]:
    """Holds one proposed action until the user approves it in their next message.

    A yes counts only if the app has shown the action, so nobody approves something unseen, and
    only if every word of it fits what the app showed. A model can't write a user message, so it
    can't approve anything itself.
    """

    def __init__(self, called: str = "this") -> None:
        self._called = called
        self._action: Action | None = None
        self._offer = NOTHING
        self._shown = False
        self._approved = False
        self._done = 0

    def begin_turn(self, user_text: str) -> None:
        """Decide whether this message approves the action, which it must do or lose it."""
        self._approved = self._shown and is_plain_yes(user_text, self._offer)
        if not self._approved:
            self._action = None

    def propose(self, action: Action, words: Words, *details: tuple[str, str]) -> None:
        """Hold a new action with the details to show. An earlier yes doesn't cover it."""
        self._action, self._offer = action, Offer(words, details, self._done)
        self._shown = self._approved = False

    def show(self) -> str:
        """Return what the app must show now, if anything, and record that it was shown.

        The text comes from the proposal that `take` will release, never from the model's account
        of it.
        """
        self._shown = self._action is not None
        if not self._shown:
            return ""
        # The model writes some values, so each stays on one line where it can't imitate another.
        lines = [f"{label}: {' '.join(value.split())}" for label, value in self._offer.details]
        first = f"Check {self._called} before you approve it."
        return "\n".join([first, *lines, "Reply yes only if every detail is right."])

    def take(self) -> Action | None:
        """Return the action if it is approved. Each approval works once."""
        if not self._approved:
            return None
        action = self._action
        self._action, self._shown, self._approved = None, False, False
        self._done += 1
        return action

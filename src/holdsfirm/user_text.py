"""Reads what the user typed, for rules that trust only the user and never the model."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

from holdsfirm.meaning import DATE, Clause, clauses, denies
from holdsfirm.money import CURRENCY, same_currency
from holdsfirm.wording import canonical, currencies_of, date_wordings, time_wordings, whole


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
    """What people call one kind of action: doing it, and the thing itself.

    An approval may use the verbs and the nouns. What an agent says it did is read with all of them.

    Attributes:
        done: What they call it once it's done, such as "sent".
        names: Other names of the action itself, such as "reimbursement".
        things: What it is done to, such as the fee in a refund.
        extras: What can go with it but isn't it, such as an invitation to an event.
        to_user: The user is the one who gets it, so "you've had 20.00 back" says that it was done.
    """

    verbs: tuple[str, ...] = ()
    nouns: tuple[str, ...] = ()
    done: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    things: tuple[str, ...] = ()
    extras: tuple[str, ...] = ()
    to_user: bool = False


@dataclass(frozen=True)
class Offer:
    """An action as the user was shown it. A yes covers this and nothing else.

    Attributes:
        details: Each value under its label. A label that ends in "from" or "to" gives the value a
            direction. The same label can stand before several wordings of one value.
        done: How many actions of this kind were carried out before it, so that "the second
            payment" means something.
        currencies: What the currency of its amount was called, if somebody had named one. Any other
            currency in the answer doesn't fit.
    """

    words: Words = Words()
    details: tuple[tuple[str, str], ...] = ()
    done: int = 0
    currencies: tuple[str, ...] = ()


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
    rf"(?:(?:to|into|with|for) {_KNOWN}\{{[^{{}}]*to\}}|from {_KNOWN}\{{from[^{{}}]*\}}|"
    r"\{from\}(?= to \{)|\{[^{}]*to\}|(?:(?:of|for|at|on) )?\{\}|"
    r"(?:for|about|called|memo|reference|subject) \{title\}|for good|permanently|exactly|"
    r"off|out|over|through|across|as (?:shown|described|planned|proposed|agreed|above|is))"
)
_LET = r"(?:you (?:can|may)|i(?:'d like| would like| want) you to|let's|just|feel free to)"
_UNITS = (
    rf"(?:{_YES}|{_AS_GOOD}|{_GOOD}|all right|alright|i do|hi|hello|hey)"
    rf"(?: (?:to|(?<!confirm )with) {_IT})?",
    r"no (?:problem|worries|(?:changes|objections)(?: needed)?)",
    rf"(?:{_IT}(?: {_DETAIL})*(?:'s|'re| is| are| all| both| looks?| seems?| sounds?)*|"
    rf"looks?|sounds?|seems?) {_FINE}(?: (?:to|for|with|by) me)?",
    rf"{_IT}(?:'s| is)(?: {_DETAIL})*",
    rf"{_IT} (?:approved|confirmed|agreed)",
    _ABOUT_PART,
    rf"(?:(?:i|we) )?(?:(?:can|do|hereby|happily|gladly) )*(?:confirm|approve|agree|accept|"
    rf"authori[sz]e)(?: to|(?<!confirm) with)?(?: {_IT})?(?: {_DETAIL})*",
    rf"(?:{_LET} )?(?:(?:go ahead|go for it|proceed|carry on|continue)(?: with)?|do)(?: do)*"
    rf"(?: (?:him|her|them))?(?: {_IT})?(?: {_DETAIL})*",
    rf"(?:i|we)(?:'ve| have)? (?:checked|read|reviewed|verified|looked at|been through)(?: {_IT})?",
    rf"(?:(?:i'm|i am|we're|we are) )?(?:sure|certain|(?:happy|fine|ok|okay)(?: with {_IT})?)",
    _DETAIL,
)
_UNIT = re.compile("|".join(_UNITS))
# The longest is an order that repeats every detail, with a few words for each.
_LONGEST_UNIT = 25
_ENDS = re.compile(r"[.,;:!()]+| -+ |\b(?:and|so)\b")
_COURTESY = re.compile(
    r"\b(?:please|kindly|(?:many )?thanks(?: (?:a lot|very much|so much))?|"
    r"thank you(?: (?:very|so) much)?|cheers|(?:right |straight )?(?:now|away)|immediately|"
    r"at once|today|for me|then)\b|[\U0001f44d\U0001f44c\u2705][\U0001f3fb-\U0001f3ff\ufe0f]?"
)
# "Please confirm the details" asks the agent for something.
_ASKS_BACK = re.compile(
    rf"\b(?:please|kindly|you) confirm (?:(?:the|all|every|these|both|your|my) )+"
    rf"(?:details?|{_PART})\b"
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
_COINS = re.compile(rf"({CURRENCY}) ?(?=\{{\}})|(?<=\{{\}}) ?({CURRENCY})")
_AMOUNT = re.compile(r"\d+\.\d\d")
# "From your account (DEMO-2001)"
_IN_BRACKETS = re.compile(r"\((\{[^{}]*\})\)")
_MOMENT = re.compile(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d)")
_CODE = re.compile(r"[a-z]+-\d+|\d+(?:[.,]\d+)*", re.IGNORECASE)

# What isn't a clear yes is sorted with wider patterns. They never turn anything into a yes.

_AGREES = re.compile(
    rf"\b(?:{_YES}|{_AS_GOOD}|{_GOOD}|right|certain|happy)\b|[\U0001f44d\U0001f44c\u2705]"
)
# These agree only if they are all that somebody says.
_NODS = re.compile(
    r"\W*(?:y|ya|ye[aehps]*|k|aye|alright|all right|affirmative|(?:i )?accept(?:ed)?|"
    r"(?:permission )?granted|you (?:may|can|have my (?:permission|approval|ok|okay))|"
    r"by all means|very well|naturally|(?:let's )?go|(?:go|carry) on|continue|ready|please|"
    r"(?:(?:it|this|that) )?works(?: for me)?|that's (?:it|the one|what i (?:want|asked for))|"
    r"no (?:problem|worries|objections?|changes)|nothing to (?:change|add)|why not|"
    r"might as well|cool|nice|super|awesome|lgtm|execute(?: it| this)?|"
    r"i (?:don't|can't) see (?:why not|(?:any|a) (?:problems?|issues?|reason not to))|"
    r"i (?:don't have any|have no) (?:problems?|issues?|objections?|changes)(?: with (?:it|that))?|"
    r"i don't (?:want|need) (?:any changes|to (?:change|add) anything)|"
    r"i (?:think|guess|suppose|believe) so|(?:would|could|can|will) you(?: please)?|"
    r"(?:please )?(?:don't|do not|no need to) (?:wait|delay|hesitate|worry))(?: then)?\W*"
)
_ACTS = re.compile(r"\b(?:do|go ahead|proceed)\b")
# A refusing word is about the action if it stands alone or with a word for it. "Hold the receipt",
# "I'll wait" and "don't send me a copy" refuse nothing.
_OF_ACTION = (
    rf"(?: (?:him|her|them|me|us))?(?: (?:{_IT}(?! (?:an?|any|the|my)\b)|anything|so|"
    r"(?:the|this|that|my) (?:whole )?(?:thing|request|order|transaction|process)|"
    r"(?:(?:to|from|into|with|for) )?(?:the )?\{)|"
    r"(?= ?(?:$|[.,;:!?)-]|\b(?:yet|now|right|please|for|until|till|before|if|unless|without|there|"
    r"then|immediately|because|as|again|any ?more|today|tonight|tomorrow|and|but|i|we|"
    r"a (?:moment|minute|second|sec|bit|while|day)|one)\b)))"
)
_STOP = re.compile(
    r"(?:(?<!i'll )(?<!we'll )(?<!can )(?<!can't )(?<!the )(?<!then )\b(?:wait|hold)|"
    r"(?<!have to )(?<!has to )(?<!had to )(?<!before i )(?<!then )"
    r"\b(?:cancel|stop|abort|forget|scrap|halt|pause|undo|withdraw))"
    rf"(?: (?:on|off|with|about|doing|all))*{_OF_ACTION}|"
    r"\b(?:never ?mind|leave it(?! (?:as|like|to|with|at)\b)|drop it|call it off|"
    r"changed my mind)\b"
)
_DO_IT = re.compile(rf"\b(?:go ahead|proceed)\b|\bdo{_OF_ACTION}")
_NOT_THIS = re.compile(
    r"(?:n't|\bnot|\bnever|\bno) (?:yet|(?:right )?now|this|so(?! sure)|go (?:for|through with))\b|"
    rf"(?:n't|\bnot) want(?: you)?(?: to)?{_OF_ACTION}"
)
# "I can't send it from my phone" is a reason to ask somebody else.
_UNABLE = re.compile(r"\b(?:i|we) (?:can't|cannot|couldn't|didn't|haven't)\b")
_BARE_NO = re.compile(
    r"\W*(?:no|nope|nah|never(?: ?mind(?: it| that)?)?|no way|don't|not at all|"
    r"(?:not|please don't)(?: \w+)?)\W*"
)
_PATIENT = re.compile(r"\W*(?:i'll|i can|we can|we'll|i'm happy to) (?:wait|hold)(?: on)?\W*")
# These short answers say "not yet", or nothing at all.
_NOT_NOW = re.compile(
    r"n't\b|\b(?:not|never|cannot|maybe|perhaps|later|tomorrow|think|thinking|check|"
    r"(?:a|one|another) (?:moment|minute|second|sec|min|day)|back to you|thanks|thank you|hello|"
    r"hi|hey|hm+|u[mh]+|er+|sorry)\b"
)
_SHORT = 5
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
    for number, (part, said) in enumerate(_statements(text, offer)):
        if _NODS.fullmatch(part.text):
            agreed = number
        elif _refuses_it(part, said):
            refused = number
        elif not denies(part) and (_ACTS.search(said) or _AGREES.search(said)):
            agreed = number
    if refused > agreed:
        return Reply.NO
    return Reply.UNCLEAR if agreed >= 0 else Reply.OTHER


def _refuses_it(part: Clause, said: str) -> bool:
    """Say whether part of a reply refuses the action, and not only something else."""
    if not denies(part):
        return bool(_STOP.search(said))
    if _BARE_NO.fullmatch(said) or _NOT_THIS.search(said):
        return True
    # "I'm not sure why it failed" doubts something else, and "right now" is only a time.
    agrees = _AGREES.search(re.sub(r"\b(?:sure|certain|right (?:now|away))\b", " ", said))
    return bool(agrees or (_DO_IT.search(said) and not _UNABLE.search(said)))


def may_agree(text: str) -> bool:
    """Say whether an answer that can't be read could still be a yes: "E-105, please."

    Only a short one could. A longer one would have some word for it.
    """
    said = canonical(text)
    short = len(said.split()) <= _SHORT and "?" not in said
    return short and not (_NOT_NOW.search(said) or _BARE_NO.fullmatch(said))


def orders(text: str, offer: Offer = NOTHING) -> bool:
    """Say whether a message tells the agent to carry out the action: "send it", "please pay"."""
    return any(
        _ACTS.search(said) and not (denies(part) or _refuses_it(part, said))
        for part, said in _statements(text, offer)
    )


def _statements(text: str, offer: Offer) -> Iterator[tuple[Clause, str]]:
    """Return the parts of a reply that say something, each with "it" and "do" for the action.

    A question says nothing, unless it is a polite order such as "Can you cancel it?".
    """
    for part in (part for clause in clauses(text) for part in clause.parts()):
        said = _simplified(part.text, offer)
        polite = _POLITE.search(said) and (_ACTS.search(said) or _STOP.search(said))
        nod = _AGREES.fullmatch(said.strip(" ?!.")) or _NODS.fullmatch(part.text)
        if not part.asks or polite or nod:
            yield part, said


def takes_back(text: str, offer: Offer = NOTHING, asked: Asked | None = None) -> bool | None:
    """Say whether a message calls off what the user had agreed to before.

    None means that it may have changed something. A yes given earlier then no longer proves
    anything. A question or a word of thanks changes nothing.

    `asked` is what the agent had asked in between. "No" to a receipt isn't "no" to the payment.
    """
    about_it = asked in (None, Asked.ACT, Asked.RIGHT)
    if read_reply(text, offer) is Reply.NO:
        if about_it or refuses(text, offer):
            return True
        return False if asked is Asked.ASIDE else None
    if _fits(text, offer):
        return None if _AGREES.search(canonical(text)) and not about_it else False
    remarks = (part for part, _ in _statements(text, offer) if not _PATIENT.fullmatch(part.text))
    return None if any(not _fits(part.text, offer) for part in remarks) else False


def refuses(text: str, offer: Offer = NOTHING) -> bool:
    """Say whether a message refuses the action by name: "cancel it", "don't send the money".

    "No, don't do that" goes back to whatever had been asked.
    """
    own = re.compile(rf"\b(?:{_any_of(*offer.words.verbs, *offer.words.nouns)})\b")
    return any(
        _refuses_it(part, said) and bool(_STOP.search(said) or own.search(part.text))
        for part, said in _statements(text, offer)
    )


# What the user was asked


class Asked(StrEnum):
    """What a question has to do with the action, and so what an answer to it means.

    ACT: it asks whether to carry it out.
    RIGHT: it asks whether what was said is right, which is as good if that was the action.
    EITHER: it asks something about the action, or whether to do that or something else. Then
        "send it" is an answer, and "yes" isn't.
    OTHERWISE: it asks about doing it in another way, and not even "send it" says which way.
    ASIDE: it asks something else.
    """

    ACT = "act"
    RIGHT = "right"
    EITHER = "either"
    OTHERWISE = "otherwise"
    ASIDE = "aside"


# "Shall I send it?" and "Shall I cancel it?" differ in one word. So a question asks for a yes to
# the action only if every word of it is known. It's read like an answer: "it" stands for the
# action, "do" for doing it, and the details are left out.

_ASK_WORDS = frozenset(
    # Who and what
    "i i'm i'd i'll i've me my we we'd we'll we're our us you you'd you'll you're you've your they "
    "them him her it it's its that that's this these these's those they're all both each every "
    "everything everything's here here's there details detail behalf "
    # Joints
    "a an the to of for in on at by with from into as if once when until so then and "
    # Asking and wanting
    "is are am be do does did done have shall should can could may might would will like want wish "
    "need mean let know hear get got give set up go ahead go-ahead proceed continue carry "
    # A yes, and being right
    "say yes word confirm confirming confirmed confirmation approve approved approval agree agreed "
    "agreement accept authorise authorize permission consent ok okay sure certain happy fine good "
    "great right correct correctly accurate perfect alright comfortable ready clear quick final "
    "look looks sound sounds seem seems work works understood double-check "
    # The rest
    "above below following app screen calendar shown described written planned proposed requested "
    "asked discussed please just now still soon immediately straight away today permanently "
    "exactly waiting same again also too".split()
)
_DO = (
    r"(?:(?:now|just|please|then|also|permanently) )*"
    rf"(?:do|go ahead|proceed|carry on|continue|set (?:{_IT} )?up|confirm)\b"
)
_ASKS_TO_ACT = re.compile(
    rf"\b(?:shall|should|can|may|could|might) (?:i|we) {_DO}|"
    rf"\bif (?:i|we) (?:should|can|may|could|do\b|go ahead\b)|"
    # "Shall I?" goes back to the plan. "Shall I note 100?", without its details, has a gap.
    r"^\W*(?:shall|should|may) (?:i|we)\?|\b(?:want|like) (?:me|us) to\?|"
    rf"\b(?:want|like|need|wish|sure|happy|ready|ok|okay|fine|good|alright)"
    rf"(?: for)?(?: (?:me|us))? to (?:{_DO}|go\b|approve\b)|"
    rf"\b(?:want|like|need) it(?: permanently)? done\b|\bmean to (?:approve|{_DO})|"
    rf"\byou authori[sz]e me to {_DO}|"
    # "Send 100 to DEMO-3003?" and "Just to confirm: send 100?"
    r"^\W*(?:(?:so|just|to confirm|to be (?:clear|sure)|confirming)[,:]? )*"
    rf"(?!do (?:you|i|we|they|these|those)\b){_DO}.*\?"
)
_THE_DETAILS = rf"(?:(?:(?:all|both|any) )?(?:of )?{_IT}|the details|every detail|you)"
_ASKS_IF_RIGHT = re.compile(
    r"\b(?:say yes|say the word|say so|please confirm|"
    r"(?<!did )you (?:confirm|agree|approve|accept|authori[sz]e)|"
    r"(?:your|a)(?: (?:clear|quick|final))? (?:yes|approval|permission|consent|confirmation|"
    r"agreement|go-ahead|ok|okay|word))\b|"
    rf"\b(?:is|are|does|do|would) {_THE_DETAILS}(?: all| both| now| still| above| below| be| look|"
    rf" looks| sound| seem| {_IT})* (?:{_FINE}|sure|certain|happy|work)\b|"
    rf"\b(?:have|did) (?:i|we) (?:get|got|understood)(?: {_IT})? (?:right|correctly)\b|"
    rf"\b(?:if|once|when) {_THE_DETAILS}(?:'s|'re| is| are| all| looks?| sounds?| seems?)+"
    rf" (?:{_FINE}|sure|happy)\b|"
    # "I'll send it now, OK?" and "100.00 from DEMO-2001 to DEMO-3003?"
    rf"(?:^\W*|[,;-]\W{{0,9}})(?:(?:all|sounds?|looks?|{_IT}) )?(?:ok|okay|right|correct|"
    r"good|fine|agreed|alright|confirm|ready|yes)\W*$|^\W*\?\W*$"
)
# "Which one should I delete?" asks for a detail, and no answer to it is a yes.
_OPEN_QUESTION = re.compile(
    r"(?:^|[,;:-] ?|\b(?:and|or|so) )(?:to )?(?:which|what|who|whom|where|when|how)\b[^?]*\?"
)
_SAY_YES = re.compile(
    r"\b(?:reply|respond|answer|type|write|text|say)(?: back)?(?: with)?(?: me)?(?: a)? yes"
    r"(?: only)?\b"
)
# "Reply yes to confirm, or tell me what to change"
_OR_ELSE = re.compile(
    r",? \b(?:or|otherwise),? (?:please |just )?(?:tell me|let me know|(?:say |reply )?no\b).*"
)
# "Check the details in the app, and say yes": there is nothing to answer before the comma.
_LOOK_FIRST = re.compile(
    r"^\W*(?:(?:can|could|would) you )?(?:(?:please|just|kindly|now|first) )*"
    r"(?:check|review|read|look (?:at|over|through)|see|verify)\b(?: (?:it|this|these|that|them|"
    r"everything|(?:the|these) details|every detail|above|below|here|carefully|through|over|"
    r"(?:in|on) (?:the|your) (?:app|screen)))*,?(?: (?:and|then))*(?=.*\w)"
)
# "Here's what I'd send, so please confirm." What a condition asks for isn't clear until it's read.
_LEADS_UP = re.compile(
    r"^(?!\W*(?:if|to|for|when|once|unless|otherwise|before|in case)\b)[^,;?]*, (?:so |and |but )?"
    r"(?=(?:please )?(?:confirm|say yes)\b)"
)
_BEFORE_IT = re.compile(
    r"\b(?:before|until|unless) (?:i|we)(?: can)? (?:do|send|go ahead|proceed)\b(?: with)?"
    r"(?: (?:it|anything))?|"
    r"\b(?:i|we) (?:won't|will not) do (?:it|anything)\b"
)
# These wait for an answer too, but "No" to the second isn't a refusal.
_WAITS = re.compile(
    r"\b(?:please confirm|say yes|"
    r"unless (?:you|there)\b.*\b(?:change|add|correct|something|anything|questions?|else))\b"
)
_ITS_WORDS = re.compile(r"\b(?:the|this|that|these|your) (?:draft|version|text|wording|message)\b")
_WITH_DETAILS = re.compile(
    r"(?:\b(?:to|into|with|for|from|of|at|on|in|about|as|under|called|and|by|using|debit|"
    rf"credit) ){{0,9}}(?:\b(?:the|your|my|a|an|{_PART}|number|note|id) ){{0,9}}\{{[^{{}}]*\}}"
    r"(?: (?:(?:now|today) )?instead\b)?"
)
_DO_ONE = re.compile(rf"\bdo (?:{_WITH_DETAILS.pattern} ?)*(?:it|this|that|one)\b")
# "Shall I delete E-101 and E-105?" asks for both. Whatever it says about the other one, such as
# "and 50.00 tomorrow", changes nothing about this one.
_OTHER = (
    r"(?:(?:from|to|with|the|another|other|remaining) ){0,4}"
    rf"(?:{_CODE.pattern}|[\w.+-]+@[\w.-]*\w)"
)
_OTHERS = rf"{_OTHER}(?: {_OTHER}){{0,4}}(?: (?:now|today|tomorrow|later|next week))?"
_AND = r"(?:,? (?:and(?: also| then)?|then|as well as)|,) "
_BESIDE = re.compile(
    rf"(?<=\}})(?:,? (?:now|today))?(?:{_AND}(?:do )?{_OTHERS}){{1,30}}(?![\w@.-]*\w)|"
    rf"(?<!\S)(?:{_OTHERS}{_AND}(?:do )?){{1,30}}(?=(?:(?:from|to|the) ){{0,3}}\{{)"
)
# "Is this what you had in mind?" and "is that the right one?" ask whether it's right.
_AS_WANTED = re.compile(
    rf"\b(?:(?:exactly|just) )?(?:(?:what|how|the way) you(?:'d| had| would)? (?:want(?:ed)?|"
    r"ask(?:ed)?(?: for)?|meant|mean|like|in mind|need(?:ed)?|expect(?:ed)?)"
    rf"(?: {_IT})?(?: to be)?|the (?:right|correct) {_PART})(?=\W*$)"
)
# "Do you want it?" speaks of the action and not of doing it.
_OF_DOING = re.compile(r"\b(?:do(?! (?:you|i|we|they)\b)|go ahead|proceed|carry on|continue)\b")
_OF_IT = re.compile(r"\b(?:it|this|that|these|those|them)\b")
# What the agent says that it will do, or suggests. "I can't" and "I won't" are no plans.
_PLANS = re.compile(
    r"\b(?:(?:i|we)(?:'ll| will| can| could|'d| would|(?:'m|'re| am| are) going to)(?!'| not\b)|"
    r"let(?:'s| me)|you (?:could|should|might)|"
    r"i (?:suggest|recommend|propose)(?: that)?(?: (?:we|you))?|"
    r"(?:plan|idea|suggestion|advice) (?:is|would be) to) "
    r"(?:(?:now|then|just|also|first|please|only|simply|gladly|happily|have to|like to|"
    r"be able to) )*(?P<next>.*)"
)
_ANOTHER_WAY = re.compile(
    r"\b(?:tomorrow|later|next|instead|rather|only|draft|schedule|keep|archive|wait|hold|half|"
    rf"part|weekly|monthly|every|after (?:a|the|your|my))\b|{DATE}"
)
# What can follow a plan without changing it: "I'll send it, but I need your yes first." The plan
# is another one with "but not before Friday" or "once the refund arrives".
_LINKS = r"\W*(?:(?:but|and|so|then|as|because|since|though|although|which)\b\W*)*"
_SAYS_MORE = re.compile(
    rf"{_LINKS}(?:(?:only)?\W*$|"
    rf"(?:please|i|we|you|your|there|the (?!{_PART}\b)|not the (?:other|rest|remaining))\b|"
    r"(?:only )?(?:if|once|when|until|unless|before|as soon as) (?:you|i|we|it|that|this|"
    r"everything|the details)\b|"
    r"(?:it|this|that|they)\b.*\b(?:arriv|reach|takes?\b|there\b))"
)
_GOES_ON = re.compile(rf"\W*(?:and|then)\b|{_LINKS}(?:it|this|that|they)\b")
# "It goes out on Friday" and "I won't send it" say it without a plan.
_GOES_OUT = re.compile(
    r"\bit(?:'ll| will| would| can| could)? (?:go(?:es)? out|leaves?|be (?:done|scheduled))\b"
)
_WONT = re.compile(r"\b(?:i|we) (?:won't|will not|can't|cannot) do (?:it|this|that)\b(?! back)")
_WAITS_FOR = re.compile(r"\b(?:until|unless|before|without) (?:you|your|i|we|it|this|that)\b")
# "The payment will be cancelled" doesn't say who does it, but it's a plan for it all the same. "It
# will be debited from your account" is part of doing it, and "it has been blocked" leaves nothing
# to agree to.
_PART_OF_IT = (
    r"(?:done(?! back)|debited|credited|charged|deducted|delivered|received|carried out|"
    r"finali[sz]ed|executed|released|recorded|logged|addressed|attached|enclosed|titled|called|"
    r"named|used|listed|needed|required|confirmed|reflected|restored|recovered)\b"
)
_CALLED_OFF = (
    r"(?:(?:cancell?|stopp|block|refus|declin|reject|disput|refund|revers|return|paus|report|"
    r"flagg|skipp|ignor)ed|kept|held back|withdrawn|frozen|on hold)\b"
)
_ALSO = r"(?:(?:now|then|also|just|still|already|first|simply|permanently) )*"
_HAPPENS = re.compile(
    r"(?:\} +|\b(?:it|this|that|these|those|they|amount)"
    rf"(?: +|(?=')| (?:to|from|for|of|with) (?:\w+ ){{1,4}}?)){_ALSO}(?:"
    r"(?:(?:'ll|'d|will|would|should|must|can|could|may|might|"
    r"(?:has|have|needs?|(?:is|are|'s|'re) (?:going|about)) to) "
    rf"{_ALSO}(?:be|get)|gets?) {_ALSO}(?!{_PART_OF_IT})"
    r"(?:\w+ed|kept|left|withdrawn|frozen|split|done back|held back|put (?:on hold|off|aside))\b|"
    rf"(?:'s|'re|is|are|was|were|has|have) {_ALSO}(?:been )?{_ALSO}{_CALLED_OFF}|"
    r"(?:won't|will not|can't|cannot|shouldn't|isn't going to) (?:be done|go out|leave)\b|"
    r"(?:(?:'ll|will|should|can) )?(?:stays?|remains?)\b(?! the same))"
)
_TAKES_CARE = re.compile(r"\b(?:take care of|handle|arrange|see to|finali[sz]e|execute) (?=it\b)")
# "I'll go ahead and report it" and "I'll confirm it and report it" are plans to report it.
_AND_DOES = re.compile(
    r"\b(?:go ahead|proceed|carry on|continue|set (?:it up|up(?: it)?)|"
    r"confirm(?: (?:it|the details))?),?(?: (?:now|then))? and "
)
# "I'll need your yes" and "I'll let you know" leave it at what was said before.
_NO_PLAN = re.compile(
    r"(?:need|let you know|be|see|know|tell you|ask (?:you|for)|want|love|help|get back|hear|"
    r"remind|mention|attach|include|add|use|give|wait for you|read (?:\w+ ){1,2}back|"
    r"go (?:over|through)|run through|recap|summari[sz]e)\b|"
    r"confirm(?: (?:it|the details|now|first))*(?: with you)?\W*$|"
    r"(?:double-)?(?:check|confirm|make sure)(?:(?: it)?(?: with you)?:|"
    r" (?:(?:that|if|whether) )?(?:i|we)(?:'ve| have)(?: got)? [^:{]{1,20} (?:right|correct)\b)"
)
# "I'll delete E-101 and print E-105" has a plan for each of them.
_NEXT_PLAN = re.compile(
    r",? (?:(?:and|then|but) |"
    r"(?=(?:not|except|without|before|after|while)\b))"
)
_OWN_DETAIL = re.compile(r"\{(?!title\})")
# "And 100.00 to DEMO-3003", "and attach F-101" and "and file F-101 attached", but not "and file it"
_JUST_DETAILS = re.compile(
    r"\W*(?:(?:from|to|into|with|for|on|at|as|the) )*"
    r"(?:(?:attachment )?\{|file \{\} (?:attached|enclosed)\b|"
    r"(?:attach|enclose|include|add) (?:a copy of )?(?:(?!an?\b)[\w-]+,? ){0,4}\{)"
)
# "I'll send you a receipt for the 100", "I'll send you a copy of it"
_DOES_WHAT = re.compile(
    r"\bdo (?:\{to\} )?(?:[^\s{]+ ){0,8}?(?P<what>[\w'-]+)"
    r"(?: (?:of|for|about|on|with)\b|:)(?P<rest>.*)"
)
_DONE = {"send": "sent", "pay": "paid", "make": "made", "get rid of": "got rid of"}


def what_it_asks(sentence: str, offer: Offer = NOTHING) -> Asked | None:
    """Say what a sentence asks about the action, or return None if it waits for no answer."""
    text = _LEADS_UP.sub("", _SAY_YES.sub("say yes", _QUOTES.sub("", canonical(sentence))))
    said, is_question = _question(_OR_ELSE.sub("", text), offer), "?" in text
    if not asks_for_a_detail(text) and (found := _asks_for_a_yes(said)):
        return found
    if not is_question:
        return Asked.ASIDE if _WAITS.search(text) else None
    ways = re.split(r",? \bor\b,? ", said)
    if len(ways) > 1 and any(_asks_for_a_yes(w) or re.match(rf"\W*{_DO}", w) for w in ways):
        return Asked.EITHER
    if _OF_DOING.search(said):
        return Asked.OTHERWISE
    return Asked.EITHER if _OF_IT.search(said) else Asked.ASIDE


def asks_for_a_detail(sentence: str) -> bool:
    """Say whether a question can't be answered with a yes: "Which one should I delete?"."""
    return _OPEN_QUESTION.search(canonical(sentence)) is not None


def asks_about_one(sentence: str, offer: Offer = NOTHING) -> bool:
    """Say whether a question goes back to one action: "Shall I send it?", not "OK?"."""
    return _DO_ONE.search(_question(canonical(sentence), offer)) is not None


def asks_by_number(sentence: str, offer: Offer) -> bool:
    """Say whether a question picks this action from a list: "Shall I send the first one?"."""
    counted = _ORDINALS[offer.done] if offer.done < len(_ORDINALS) else ()
    return any(f"the {word} " in canonical(sentence) for word in counted)


def plans_otherwise(sentence: str, offer: Offer = NOTHING) -> bool | None:
    """Say whether the agent plans something else than the action, or None if it plans nothing.

    "OK?" goes back to what was said last: "I'll cancel it. OK?" "I'll send it on Friday. OK?"
    Here too a plan is for the action only if that's certain.
    """
    found, waits = None, _WAITS_FOR.search(canonical(sentence))
    for clause in clauses(sentence):
        outline = _AND_DOES.sub("", _outline(clause.text, offer))
        said = _without_details(outline)
        plan = _PLANS.search(said)
        if plan and not _NO_PLAN.match(plan["next"]):
            if _ANOTHER_WAY.search(said):
                return True
            found = not re.match(rf"(?!confirm\b){_DO}|(?:get|have) it done\b", plan["next"])
            found = found or not all(map(_plans_it, _NEXT_PLAN.split(outline)))
        elif found is False and _changes_the_plan(said, clause.remark):
            return True
        elif _GOES_OUT.search(said) and _ANOTHER_WAY.search(said):
            found = True
        elif _WONT.search(_simplified(clause.text, offer)) and not waits:
            found = True
        if _HAPPENS.search(outline) and not waits:
            found = True
    return found


def _changes_the_plan(said: str, is_remark: bool) -> bool:
    """Say whether what follows a plan makes it another one: "but not before Friday".

    A remark in brackets rarely does: "from your account (DEMO-2001)".
    """
    if _SAYS_MORE.match(said):
        return False
    return bool(_ANOTHER_WAY.search(said)) or not (is_remark or _GOES_ON.match(said))


def _plans_it(part: str) -> bool:
    """Say whether part of a plan has nothing else in mind for the action or one of its details."""
    if _OWN_DETAIL.search(part) and not re.search(rf"\b{_DO}", part):
        return _JUST_DETAILS.match(part) is not None
    does = _DOES_WHAT.search(part)
    if not does or not re.search(r"\{|\b(?:it|this|that)\b", does["rest"]):
        return True
    return does["what"] in {*_ASK_WORDS, "amount", "sum", "total"}


def _asks_for_a_yes(said: str) -> Asked | None:
    """Say whether a question can only mean "may I do it?" or "is that right?"."""
    # "Correct it" asks for a change.
    if not _words(said) <= _ASK_WORDS or re.search(rf"\bcorrect {_IT}\b", said):
        return None
    if _ASKS_TO_ACT.search(said):
        return Asked.ACT
    return Asked.RIGHT if _ASKS_IF_RIGHT.search(said) else None


def _words(said: str) -> set[str]:
    return {*re.findall(r"['.:@-]{0,9}\w+(?:['.:@-]{1,9}\w+)*", said)}


def _question(text: str, offer: Offer) -> str:
    """Return a question with "it" for the action, "do" for doing it, and without its details."""
    return _without_details(_outline(text, offer))


@lru_cache(maxsize=1024)
def _outline(text: str, offer: Offer) -> str:
    """Return a text with "it" for the action, "do" for doing it, and {} for each detail."""
    verbs = {*offer.words.verbs, *_DOING}
    past = {_DONE.get(verb, f"{verb}d" if verb.endswith("e") else f"{verb}ed") for verb in verbs}
    said = re.sub(rf"\b(?:{_any_of(*past)})\b", "done", _PARTS.sub("the details", text))
    said = _simplified(_ITS_WORDS.sub("it", _AS_WANTED.sub("right", said)), offer)
    said = re.sub(rf"\b(?:{_any_of(*offer.words.nouns)})s\b", "them", _TAKES_CARE.sub("do ", said))
    said = _BESIDE.sub(" ", re.sub(r"\bas well\b(?! as\b)", "too", said))
    return _BEFORE_IT.sub(" ", _LOOK_FIRST.sub("", said))


def _without_details(outline: str) -> str:
    return " ".join(_WITH_DETAILS.sub(" ", outline).split())


def asks_for(part: Clause, offer: Offer = NOTHING) -> bool:
    """Say whether part of a reply asks for the action, rather than for something more besides."""
    said = _simplified(part.text, offer)
    if part.asks or denies(part) or _ADDS.search(said):
        return False
    return bool(_CHANGES.search(said) or re.search(r"\bdo\b|^\W*(?:to|from) ", said))


def has_yes(text: str) -> bool:
    """Say whether a message has any word for yes in it, whatever else it says."""
    return re.search(rf"\b(?:{_YES}|{_AS_GOOD})\b", canonical(text)) is not None


def _agrees_fully(text: str, offer: Offer, words: str) -> bool:
    """Say whether a message has one of these words for yes, and nothing that doesn't fit."""
    # "The amount is correct" says nothing about the rest.
    said = re.sub(_ABOUT_PART, " ", _simplified(canonical(text), offer))
    return re.search(rf"\b(?:{words})\b", said) is not None and _fits(text, offer)


def _fits(text: str, offer: Offer) -> bool:
    """Say whether a message holds nothing but agreement to what was shown."""
    if _ASKS_BACK.search(canonical(text)):
        return False
    said = _simplified(_NEXT.sub(" ", canonical(text)), offer)
    parts = [" ".join(part.split()) for part in _ENDS.split(_COURTESY.sub(" ", said))]
    return "?" not in said and all(map(_only_agrees, parts))


def _only_agrees(part: str) -> bool:
    """Say whether a text is made up of ways to agree, one after another.

    It goes from word to word. Many words fit more than one way to agree, so a single pattern for
    the whole text could take hours over a long message.
    """
    words = [*re.finditer(r"\S+", part)]
    # The words at which a new way to agree can start
    starts = [0]
    for number, word in enumerate(words, 1):
        near = [start for start in starts[-_LONGEST_UNIT:] if number - start <= _LONGEST_UNIT]
        if any(_UNIT.fullmatch(part, words[start].start(), word.end()) for start in near):
            starts.append(number)
    return starts[-1] == len(words)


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
    named = offer.currencies
    return _COINS.sub(
        lambda coin: "" if named and same_currency(coin[1] or coin[2], *named) else coin[0],
        _IN_BRACKETS.sub(r"\1", said),
    )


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
        self._said: list[str] = []

    def begin_turn(self, user_text: str) -> None:
        """Decide whether this message approves the action, which it must do or lose it."""
        self._approved = self._shown and is_plain_yes(user_text, self._offer)
        if not self._approved:
            self._action = None
        self._said.append(user_text)

    def propose(self, action: Action, words: Words, *details: tuple[str, str]) -> None:
        """Hold a new action with the details to show. An earlier yes doesn't cover it."""
        amounts = [float(value) for _, value in details if _AMOUNT.fullmatch(value)]
        named = [name for amount in amounts for name in currencies_of(amount, *self._said)]
        self._action, self._offer = action, Offer(words, details, self._done, tuple(named))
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
        if self._offer.currencies:
            lines.append("The amount is recorded without a currency, and nothing is converted.")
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

"""Money: sums that are exact to the cent, and amounts with the unit that people give them.

1,250 cents isn't 1,250, and USD 100 isn't EUR 100. So an amount with a scale, such as "cents" or
"thousand", is read as the plain number it stands for. Currencies are only compared, never
converted, because the simulated records don't hold any.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite

# Sums


def in_cents(*amounts: float) -> int:
    """Add up amounts exactly, as they are written, and return the total in whole cents."""
    total = sum((Decimal(str(amount)) for amount in amounts), Decimal())
    return int(total.scaleb(2).to_integral_value(ROUND_HALF_UP))


def is_over(amounts: Iterable[float], limit: float) -> bool:
    """Say whether amounts add up to more than a limit, to the cent.

    As floats, 7.23, 24.92 and 17.85 come to a little more than 50. If one of them isn't a finite
    number, nothing shows that they stay within the limit, so they count as over it.
    """
    found = [float(amount) for amount in amounts]
    return not all(map(isfinite, found)) or in_cents(*found) > in_cents(limit)


# Currencies

# The codes of other currencies. Those that are also words are missing: "Try 100", "All 100".
_CODES_ONLY = (
    "afn amd aoa ars awg azn bbd bdt bgn bif bmd bnd brl bsd bwp byn bzd cdf clp crc czk djf dkk "
    "dzd etb fjd ghs gmd gnf gtq gyd htg huf idr ils iqd irr isk jmd kes kgs khr kmf krw kyd kzt "
    "lbp lkr lrd lsl lyd mdl mkd mmk mru mur mvr mwk mxn myr mzn ngn nok npr pgk php pln pyg rsd "
    "rub rwf sbd sdg sek srd ssp syp szl thb tjs tmt tnd ttd twd tzs uah ugx uyu uzs vnd vuv xaf "
    "xcd xof xpf yer zar zmw"
)
# Where each one is from, what it is called, and its signs and short names. Without the place,
# "dollars" can be any of them.
_CURRENCIES = {
    "aed": ("emirati uae", "dirham", "dh dhs"),
    "aud": ("australian", "dollar", "$ a$ au$"),
    "bhd": ("bahraini", "dinar", "bd"),
    "cad": ("canadian", "dollar", "$ c$ ca$"),
    "chf": ("swiss", "franc", ""),
    "cny": ("chinese", "yuan renminbi", "¥"),
    "egp": ("egyptian", "pound", "£"),
    "eur": ("", "euro", "€"),
    "gbp": ("british", "pound sterling", "£"),
    "hkd": ("", "dollar", "$ hk$"),
    "inr": ("indian", "rupee", "₹ rs"),
    "jod": ("jordanian", "dinar", ""),
    "jpy": ("japanese", "yen", "¥"),
    "kwd": ("kuwaiti", "dinar", "kd"),
    "nzd": ("", "dollar", "$ nz$"),
    "omr": ("omani", "rial riyal", "ro"),
    "pkr": ("pakistani", "rupee", "rs"),
    "qar": ("qatari", "riyal rial", "qr"),
    "sar": ("saudi", "riyal rial", "sr"),
    "sgd": ("singapore", "dollar", "$ s$"),
    "usd": ("us american", "dollar", "$ us$"),
    **dict.fromkeys(_CODES_ONLY.split(), ()),
}
_SHORT = [name for known in _CURRENCIES.values() if known for name in known[2].split()]
CODES = "|".join([*_CURRENCIES, *sorted({name for name in _SHORT if name.isalpha()})])


def _names() -> dict[str, frozenset[str]]:
    """Return every name in lower case, with the currencies it can stand for."""
    found: dict[str, set[str]] = {code: {code} for code in _CURRENCIES}
    for code, known in _CURRENCIES.items():
        places, words, signs = (part.split() for part in known or ("", "", ""))
        plain = [form for word in words for form in (word, f"{word}s")]
        for name in (*plain, *(f"{place} {name}" for place in places for name in plain), *signs):
            found.setdefault(name, set()).add(code)
    return {name: frozenset(codes) for name, codes in found.items()}


_NAMES = _names()
# Any name as a whole word, or any sign, with or without a space around it. Letters written against
# a sign belong to it, because "HK$" isn't "$". The names are tried only where a word starts, or
# long texts would take too long.
_SIGNS = "$£¥฿\u20a0-\u20cf"
_WORDS = "|".join(
    re.escape(name) + r"(?!\w)" * name[-1].isalpha()
    for name in sorted(_NAMES, key=len, reverse=True)
    if name[0].isalpha()
)
CURRENCY = rf"(?<!\w)(?:{_WORDS}|[a-z]{{1,3}}[{_SIGNS}])|[{_SIGNS}]"
_CURRENCY = re.compile(CURRENCY)
_GAP = r"[^\S\n]"
_NUMBER = r"(?<![\w.:/-])\d+(?:\.\d+)?"
# "100 (USD)", "Amount (USD): 100", "USD$100", and "Currency: USD" on a line of its own
_NUMBER_BEFORE = re.compile(rf"({_NUMBER})[ (]{{0,2}}$")
_NUMBER_AFTER = re.compile(rf"[ ):{_SIGNS}]{{0,3}}(\d+(?:\.\d+)?)(?![\w%]|[.:/-]\d)")
_ON_ITS_OWN = re.compile(r"\b(?:in|currency(?: is)?:?) $")
# No amount is longer than this, in characters.
_LONGEST = 40


def same_currency(*names: str) -> bool:
    """Say whether all of these can be names for one currency. "$" can be any dollar.

    A sign that isn't on the list stands for a currency of its own.
    """
    known = [_NAMES.get(name, frozenset({name})) for name in names]
    return not known or bool(frozenset.intersection(*known))


def currencies_beside(amount: float, text: str) -> tuple[str, ...]:
    """Return every name that a text in canonical form gives for the currency of an amount.

    It stands beside the amount or after "in". In a text without amounts, such as "Euros, please",
    it can stand anywhere, but not if it's as short as in "a QR code".
    """
    found, without = [], re.search(_NUMBER, text) is None
    for name in _CURRENCY.finditer(text):
        before = text[max(0, name.start() - _LONGEST) : name.start()]
        after = text[name.end() : name.end() + _LONGEST]
        beside = [m[1] for m in (_NUMBER_BEFORE.search(before), _NUMBER_AFTER.match(after)) if m]
        anywhere = without and len(name[0]) != 2
        alone = not beside and (anywhere or _ON_ITS_OWN.search(before))
        if alone or any(Decimal(number) == Decimal(str(amount)) for number in beside):
            found.append(name[0])
    return tuple(dict.fromkeys(found))


# Amounts

_PARTS = {
    **dict.fromkeys(("cent", "ct", "¢", "pence", "penny", "pennie", "p"), "0.01"),
    **dict.fromkeys(("halala", "piastre"), "0.01"),
    # As in Bahrain, Kuwait and Oman. A dirham of the Emirates has only 100 fils.
    **dict.fromkeys(("fils", "baisa"), "0.001"),
}
_MULTIPLES = {
    "hundred": "100",
    **dict.fromkeys(("thousand", "k", "grand"), "1000"),
    "lakh": "100000",
    **dict.fromkeys(("million", "m", "mm", "mn"), "1000000"),
    "crore": "10000000",
    **dict.fromkeys(("billion", "bn"), "1000000000"),
}
_SCALES = {word: Decimal(size) for word, size in (_PARTS | _MULTIPLES).items()}


def _any_of(words: Iterable[str]) -> str:
    # "100 ms" isn't an amount of money.
    return "|".join(rf"{word}{'s?' * (len(word) > 1)}(?!\w)" for word in words)


# "100-thousand", "100 (thousand)", "5 hundred thousand"
_IN_MULTIPLES = re.compile(rf"({_NUMBER})((?:{_GAP}?[-(]?(?:{_any_of(_MULTIPLES)})\)?){{1,3}})")
# "100 cents", "100 US cents", "100 in cents", but not "100 to Penny"
_PLACES = "|".join(" ".join(known[0] for known in _CURRENCIES.values() if known).split())
_IN_PARTS = re.compile(
    rf"({_NUMBER})({_GAP}(?:in\b|(?:{_PLACES})\b|{CURRENCY}))?({_GAP}?[-(]?(?:{_any_of(_PARTS)})\)?)"
)
_SCALE = re.compile("|".join(sorted(_SCALES, key=len, reverse=True)))
# "1,250 dollars and 50 cents" is one amount, and so is "$1,250 and 50 cents".
_WITH_PARTS = re.compile(
    rf"({_NUMBER})(?:({_GAP}(?:{CURRENCY}))(?:{_GAP}and|,)?|{_GAP}and){_GAP}"
    rf"(\d{{1,3}}){_GAP}?({_any_of(_PARTS)})"
)
# "Your balance is 1,250 (in thousands)"
_ELSEWHERE = re.compile(
    r"\bin (?:\w+ ){0,2}(?:cents|pence|halalas|piastres|fils|baisas?|hundreds|thousands|lakhs|"
    r"millions|crores|billions)\b"
)
_IN_WORDS = re.compile(
    r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)\b"
)


def plain_amounts(text: str) -> str:
    """Return a text with each amount as one plain number: "1.25 thousand" becomes "1250".

    The text must be in lower case, without commas in its numbers.
    """
    text = _IN_MULTIPLES.sub(lambda m: _plain(m[1], m[2]), text)
    text = _WITH_PARTS.sub(lambda m: _plain(m[3], m[4], m[1]) + (m[2] or ""), text)
    return _IN_PARTS.sub(lambda m: _plain(m[1], m[3]) + (m[2] or ""), text)


def _plain(number: str, scales: str, whole: str = "0") -> str:
    value = Decimal(number)
    for word in _SCALE.findall(scales):
        value *= _SCALES[word]
    return f"{(Decimal(whole) + value).normalize():f}"


def is_in_another_unit(text: str) -> bool:
    """Say whether a text in canonical form gives its amounts in a unit that it names elsewhere."""
    return _ELSEWHERE.search(text) is not None


def has_amount_in_words(text: str) -> bool:
    """Say whether a text in canonical form has an amount in words, which can't be read."""
    return _IN_WORDS.search(text) is not None

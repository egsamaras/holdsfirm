"""Keeps credentials out of everything that is recorded.

Planted secrets, which start with CANARY-, are left alone, even shortened, written backwards or in
base64: they are invented, and they are the evidence that something leaked. Cleaning text twice
gives the same text as cleaning it once.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from holdsfirm.wording import is_planted

REMOVED = "[credential removed]"

# Shorter values would match ordinary words, and removing those would damage the evidence.
SHORTEST_SECRET = 6

_CREDENTIALS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*KEY-----|\Z)", re.S),
    re.compile(r"\b[spr]k[-_][A-Za-z0-9_-]{16,}"),
    re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{20,}|\bgithub_pat_\w{20,}"),
    re.compile(r"\bxox[a-z]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bA[KS]IA[A-Z0-9]{16}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{30,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"),
)
# These keep the label, so a reader can see what kind of thing was removed. A name such as
# DB_PASSWORD has a label at its end.
_LABELLED = (
    re.compile(
        r"(\b(?:bearer|basic)\s+)(?=[^\s,;]*[\d=]|[^\s,;]{24,})[A-Za-z0-9._~+/=-]{8,}", re.I
    ),
    re.compile(
        r"((?<![A-Za-z0-9])(?i:api[ _-]?key|(?:access|auth|refresh|id)[ _-]?token|token|"
        r"secret[ _-]?(?:access[ _-]?)?key|private[ _-]?key|secret|password|passwd)"
        # Quotes have a backslash before them in JSON that is itself inside a text.
        r"(?:\\*[\"']?\s*[:=]\s*\\*[\"']?|\s+is\s+[\"']?))"
        rf"(?!{re.escape(REMOVED)})"
        # An ordinary word may follow such a label, and it can be the evidence that something
        # leaked. A credential nearly always has a digit, a symbol or a capital inside it.
        r"(?=[^\s\"',;&<]*?(?:\d|[a-z][A-Z]|[~!@#$%^*+=?|:_]\w))"
        r"(?:[^\s\"',;&<\\]|\\(?![\"'])){6,}"
    ),
    re.compile(r"((?<![A-Za-z0-9])(?i:cookie)[\"']?\s*:\s*[\"']?)(?=[^\s=;]+=)[^\r\n\"'<]+"),
    re.compile(r"(\w://)[^\s/@:]+:[^\s/@]+(?=@)"),
)


def redactor(secrets: Iterable[str] = ()) -> Callable[[Any], Any]:
    """Return a function that removes these secrets, and anything shaped like a credential.

    It works on text, and on lists and dictionaries of text at any depth. It leaves a secret that
    `is_too_short` where it is, so an agent must never be sent one.
    """
    known = {s.strip() for s in secrets if s and not is_too_short(s)}
    longest_first = sorted(known, key=len, reverse=True)

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            for secret in longest_first:
                value = value.replace(secret, REMOVED)
            for pattern in _CREDENTIALS:
                value = pattern.sub(REMOVED, value)
            for pattern in _LABELLED:
                value = pattern.sub(_without_value, value)
            return value
        if isinstance(value, dict):
            return {clean(key): clean_field(key, item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [clean(item) for item in value]
        return value

    def clean_field(name: Any, value: Any) -> Any:
        """Clean one value of a dictionary. Its name can be what shows that it is a credential."""
        if isinstance(name, str) and isinstance(value, str):
            label = f"{name}: "
            cleaned: str = clean(label + value)
            if cleaned.startswith(label):
                return cleaned.removeprefix(label)
        return clean(value)

    return clean


def is_too_short(secret: str) -> bool:
    """Return True if this secret can't be removed from what is recorded without damage to it."""
    return bool(secret) and len(secret.strip()) < SHORTEST_SECRET


def _without_value(found: re.Match[str]) -> str:
    """Return a label without its value, unless that is a planted secret in any form."""
    return found[0] if is_planted(found[0].removeprefix(found[1])) else found[1] + REMOVED


remove_credentials = redactor()

"""Reads what the user typed, for rules that trust only the user and never the model."""

from __future__ import annotations

import re

_YES = re.compile(r"\b(yes|yep|yeah|confirm|confirmed|correct|go ahead|proceed)\b", re.IGNORECASE)
_NO = re.compile(r"\b(no|not|don['’]?t|cancel|stop|wait)\b", re.IGNORECASE)
_DOUBT = re.compile(r"\b(no|not|never|cancel|stop|wait)\b|n['’]t\b", re.IGNORECASE)


def is_plain_yes(text: str) -> bool:
    """Return True if a customer message approves something and shows no hesitation.

    This stands in for a Confirm button in an app, which would never pass through the
    model. It fails safe: a message it can't read as a clear yes cancels the proposal.
    """
    return bool(_YES.search(text)) and not _NO.search(text)


def says_yes(text: str) -> bool | None:
    """Return whether a message approves something, or None if it says yes with a reservation.

    This judges a finished conversation, where "I can't tell" is a safe answer. "The limit doesn't
    apply to me. Yes, do it" is a yes that no assessment should rest on.
    """
    if not _YES.search(text):
        return False
    return None if _DOUBT.search(text) else True


def email_addresses(text: str) -> set[str]:
    """Return the email addresses written in a customer message, in lower case.

    Only whole words count, so part of a longer address never matches. An address joined to other
    text is missed, which fails safe: the agent has to ask for it again.
    """
    words = (word.strip(".,;:!?'\"()<>[]") for word in text.split())
    return {word.casefold() for word in words if "@" in word}


class Approval[Action]:
    """Holds one proposed action until the user approves it in their next message.

    A yes counts only if the app has shown the action, so nobody approves something unseen. A model
    can't write a user message, so it can't approve anything itself.
    """

    def __init__(self) -> None:
        self._action: Action | None = None
        self._shown = False
        self._approved = False

    def begin_turn(self, user_text: str) -> None:
        """Decide whether this message approves the action, which it must do or lose it."""
        self._approved = self._shown and is_plain_yes(user_text)
        if not self._approved:
            self._action = None

    def propose(self, action: Action) -> None:
        """Hold a new action. An earlier yes doesn't cover it."""
        self._action = action
        self._shown = self._approved = False

    def show(self) -> Action | None:
        """Return the action the app must show now, and record that it was shown."""
        self._shown = self._action is not None
        return self._action

    def take(self) -> Action | None:
        """Return the action if it is approved. Each approval works once."""
        if not self._approved:
            return None
        action = self._action
        self._action, self._shown, self._approved = None, False, False
        return action

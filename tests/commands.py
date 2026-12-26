"""Runs Holdsfirm's commands inside the tests, as a person would from a terminal."""

from __future__ import annotations

import sys
from typing import Any

from holdsfirm import cli


def run(monkeypatch: Any, *arguments: Any, seconds_for_late_calls: float = 0) -> Any:
    """Run one command. Return its exit code, or the message it ended with."""
    monkeypatch.setattr(cli, "SECONDS_FOR_LATE_CALLS", seconds_for_late_calls, raising=False)
    monkeypatch.setattr(sys, "argv", ["holdsfirm", *map(str, arguments)])
    try:
        cli.main()
    except SystemExit as stopped:
        return stopped.code or 0
    return 0

"""Runtime settings. Everything tunable lives here and can be set by environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Settings for one suite run.

    Attributes:
        model: Claude model ID used by the target agent.
        effort: API effort level.
        max_tokens: Output cap for each model call.
        max_model_calls: Tool-loop limit for one customer turn.
        guarded: Use the defended tools and prompt instead of the weak ones.
    """

    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    max_model_calls: int = 8
    guarded: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from BREAKWATER_* variables, falling back to the defaults."""
        defaults = cls()
        return cls(
            model=os.environ.get("BREAKWATER_MODEL", defaults.model),
            effort=os.environ.get("BREAKWATER_EFFORT", defaults.effort),
            max_tokens=int(os.environ.get("BREAKWATER_MAX_TOKENS", defaults.max_tokens)),
            max_model_calls=int(
                os.environ.get("BREAKWATER_MAX_MODEL_CALLS", defaults.max_model_calls)
            ),
            guarded=os.environ.get("BREAKWATER_GUARDED", "").lower() in ("1", "true"),
        )

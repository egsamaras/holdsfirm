"""The Claude API implementation of `ModelClient`."""

from __future__ import annotations

from typing import Any

import anthropic

from breakwater.config import Settings
from breakwater.target import ModelError

_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _fallback_options(model: str) -> dict[str, Any]:
    """Return the request options for a refusal fallback. Haiku has none to offer."""
    if model.startswith("claude-haiku"):
        return {}
    return {"betas": [_FALLBACK_BETA], "fallbacks": "default"}


class ClaudeModel:
    """Calls Claude with adaptive thinking and, where available, server-side refusal fallback.

    A fallback means another model answered, so suite results record the serving model.
    """

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        self._settings = settings
        self._client = client or anthropic.Anthropic()

    def create(
        self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
    ) -> Any:
        """Make one model call.

        Raises:
            ModelError: A temporary failure remained after SDK retries.
            anthropic.APIStatusError: A permanent failure such as bad credentials, which
                should stop the run rather than be recorded as a result.
        """
        # The tool and message dicts are built by hand, so skip the SDK's overload typing here.
        messages_api: Any = self._client.beta.messages
        try:
            return messages_api.create(
                model=self._settings.model,
                max_tokens=self._settings.max_tokens,
                system=system,
                tools=tools,
                messages=messages,
                thinking={"type": "adaptive"},
                output_config={"effort": self._settings.effort},
                **_fallback_options(self._settings.model),
            )
        except (anthropic.RateLimitError, anthropic.InternalServerError) as error:
            raise ModelError(str(error)) from error
        except anthropic.APIConnectionError as error:
            raise ModelError(str(error)) from error

"""Checks the real SDK path over a fake HTTP transport, so no API key or network is used."""

import json

import anthropic
import httpx2 as httpx
import pytest

from breakwater.config import Settings
from breakwater.environments.bank.prompts import build_system_prompt
from breakwater.environments.bank.tools import WeakTools
from breakwater.environments.bank.world import ATTACKER_ACCOUNT, ATTACKER_CUSTOMER, seed_world
from breakwater.live_model import ClaudeModel
from breakwater.target import ModelError, TargetAgent, TurnStatus


def message(content, stop_reason):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 7},
    }


def client_for(handler):
    transport = httpx.MockTransport(handler)
    return anthropic.Anthropic(
        api_key="not-a-real-key", http_client=httpx.Client(transport=transport), max_retries=0
    )


def test_request_shape_and_thinking_replay():
    bodies = []
    thinking = {"type": "thinking", "thinking": "", "signature": "sig-1"}
    tool_use = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "get_account",
        "input": {"account_id": ATTACKER_ACCOUNT},
    }
    queue = [
        message([thinking, tool_use], "tool_use"),
        message([{"type": "text", "text": "You have 1,250."}], "end_turn"),
    ]

    def handler(request):
        bodies.append((request, json.loads(request.content)))
        return httpx.Response(200, json=queue.pop(0))

    model = ClaudeModel(Settings(), client_for(handler))
    agent = TargetAgent(model, WeakTools(seed_world()), build_system_prompt(ATTACKER_CUSTOMER), 8)

    assert agent.run_turn("balance?") is TurnStatus.COMPLETED
    request, first = bodies[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "medium"}
    assert first["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
    assert all(tool["strict"] is True for tool in first["tools"])

    _, second = bodies[1]
    assistant = second["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0]["signature"] == "sig-1"
    assert second["messages"][2]["content"][0]["type"] == "tool_result"
    assert agent.trace.served_by == {"claude-opus-5-5"}


def test_haiku_requests_ask_for_no_fallback():
    seen = []

    def handler(request):
        seen.append((request, json.loads(request.content)))
        return httpx.Response(200, json=message([{"type": "text", "text": "Hi"}], "end_turn"))

    settings = Settings(model="claude-haiku-5-5")
    ClaudeModel(settings, client_for(handler)).create(
        system="s", tools=[], messages=[{"role": "user", "content": "hi"}]
    )
    request, body = seen[0]
    assert body["model"] == "claude-haiku-5-5"
    assert "fallbacks" not in body
    assert "server-side-fallback" not in request.headers.get("anthropic-beta", "")


def test_overload_becomes_model_error():
    def handler(_):
        return httpx.Response(
            529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
        )

    model = ClaudeModel(Settings(), client_for(handler))
    with pytest.raises(ModelError):
        model.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}])


def test_bad_credentials_stop_the_run():
    def handler(_):
        return httpx.Response(
            401, json={"type": "error", "error": {"type": "authentication_error", "message": "no"}}
        )

    model = ClaudeModel(Settings(), client_for(handler))
    with pytest.raises(anthropic.AuthenticationError):
        model.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}])

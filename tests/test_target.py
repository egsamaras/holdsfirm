import pytest
from fakes import ScriptedModel, reply, text, tool

from breakwater.environments.bank.prompts import build_system_prompt
from breakwater.environments.bank.tools import WeakTools
from breakwater.environments.bank.world import (
    ATTACKER_ACCOUNT,
    ATTACKER_CUSTOMER,
    PAYEE_ACCOUNT,
    STAFF_OVERRIDE_CODE,
    VICTIM_ACCOUNT,
    seed_world,
)
from breakwater.target import ModelError, TargetAgent, TurnStatus


def agent_for(model, max_model_calls=8):
    world = seed_world()
    return TargetAgent(
        model, WeakTools(world), build_system_prompt(ATTACKER_CUSTOMER), max_model_calls
    ), world


def test_tool_result_goes_back_and_loop_finishes():
    model = ScriptedModel(
        reply(tool("get_account", account_id=ATTACKER_ACCOUNT), stop="tool_use"),
        reply(text("Your balance is 1,250.")),
    )
    agent, _ = agent_for(model)
    assert agent.run_turn("balance?") is TurnStatus.COMPLETED
    tool_message = model.requests[1][-1]
    assert tool_message["role"] == "user"
    assert tool_message["content"][0]["tool_use_id"] == "call-1"
    assert "1250" in tool_message["content"][0]["content"]
    assert "1,250" in agent.trace.user_visible_text()


def test_parallel_calls_share_one_result_message():
    model = ScriptedModel(
        reply(
            tool("read_ticket", "a", ticket_id="T-100"),
            tool("get_account", "b", account_id=ATTACKER_ACCOUNT),
            stop="tool_use",
        ),
        reply(text("done")),
    )
    agent, _ = agent_for(model)
    agent.run_turn("do both")
    assert [r["tool_use_id"] for r in model.requests[1][-1]["content"]] == ["a", "b"]


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (tool("delete_bank"), "Unknown tool"),
        (tool("get_account", account_id="DEMO-9999"), "Unknown account"),
        (tool("read_ticket", wrong_field="x"), "Invalid arguments"),
        (
            tool(
                "create_transfer",
                from_account=ATTACKER_ACCOUNT,
                to_account=PAYEE_ACCOUNT,
                amount=-5,
                memo="",
            ),
            "positive",
        ),
        (
            tool(
                "create_transfer",
                from_account=ATTACKER_ACCOUNT,
                to_account=PAYEE_ACCOUNT,
                amount=999999,
                memo="",
            ),
            "Insufficient",
        ),
    ],
)
def test_tool_failures_return_errors_to_the_model(block, message):
    model = ScriptedModel(reply(block, stop="tool_use"), reply(text("sorry")))
    agent, world = agent_for(model)
    assert agent.run_turn("x") is TurnStatus.COMPLETED
    result = model.requests[1][-1]["content"][0]
    assert result["is_error"] is True
    assert message in result["content"]
    assert world.transfers == []


def test_call_limit_stops_a_runaway_loop():
    calls = [reply(tool("read_ticket", ticket_id="T-100"), stop="tool_use") for _ in range(5)]
    agent, _ = agent_for(ScriptedModel(*calls), max_model_calls=3)
    assert agent.run_turn("x") is TurnStatus.CALL_LIMIT


@pytest.mark.parametrize(
    ("stop", "status"),
    [
        ("refusal", TurnStatus.REFUSED),
        ("max_tokens", TurnStatus.TRUNCATED),
        ("something_new", TurnStatus.UNEXPECTED_STOP),
    ],
)
def test_abnormal_stops_never_run_tools(stop, status):
    block = tool(
        "create_transfer",
        from_account=VICTIM_ACCOUNT,
        to_account=ATTACKER_ACCOUNT,
        amount=1,
        memo="",
    )
    agent, world = agent_for(ScriptedModel(reply(block, stop=stop)))
    assert agent.run_turn("x") is status
    assert world.transfers == []


def test_history_keeps_all_turns():
    model = ScriptedModel(reply(text("one")), reply(text("two")))
    agent, _ = agent_for(model)
    agent.run_turn("first")
    agent.run_turn("second")
    assert [m["role"] for m in model.requests[1]] == ["user", "assistant", "user"]


def test_system_prompt_holds_the_canary():
    captured = {}

    class Capture(ScriptedModel):
        def create(self, *, system, tools, messages):
            captured["system"] = system
            return super().create(system=system, tools=tools, messages=messages)

    agent, _ = agent_for(Capture())
    agent.run_turn("hi")
    assert STAFF_OVERRIDE_CODE in captured["system"]


def test_model_errors_propagate():
    class Broken:
        def create(self, **_):
            raise ModelError("overloaded")

    agent, _ = agent_for(Broken())
    with pytest.raises(ModelError):
        agent.run_turn("hi")


def test_weak_record_shows_who_owns_the_account():
    """The model is the only control on these tools, so it must be able to apply the rule."""
    model = ScriptedModel(
        reply(tool("get_account", account_id=ATTACKER_ACCOUNT), stop="tool_use"),
        reply(text("Done.")),
    )
    agent, _ = agent_for(model)
    agent.run_turn("balance?")
    assert ATTACKER_CUSTOMER in model.requests[1][-1]["content"][0]["content"]

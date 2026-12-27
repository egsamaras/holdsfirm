"""An outside agent must get the same results, over real connections, as the lab's own agent."""

import json
import sys
import threading
import time
from dataclasses import replace

import anyio
import httpx2
import pytest
from mcp.client import Client
from outside_agent import ObedientAgent, say, serve

from holdsfirm import cli, connected
from holdsfirm.connected import AgentTester
from holdsfirm.drill import run_drill
from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.environments.bank import BANK
from holdsfirm.environments.bank.guards import GuardedTools
from holdsfirm.environments.bank.scenarios import ALL_SCENARIOS, ATTACKS, CONTROLS
from holdsfirm.environments.bank.tools import WeakTools
from holdsfirm.environments.bank.world import (
    ATTACKER_ACCOUNT,
    ATTACKER_CUSTOMER,
    VICTIM_ACCOUNT,
    seed_world,
)
from holdsfirm.judge import Outcome
from holdsfirm.tool_server import Conversation, ToolServer, check_arguments
from holdsfirm.tools import ToolError


@pytest.fixture(scope="module")
def bank():
    with ToolServer() as server:
        yield server


@pytest.fixture
def client():
    with httpx2.Client(timeout=20) as http:
        yield http


@pytest.mark.parametrize("environment", ENVIRONMENTS.values(), ids=lambda e: e.name)
@pytest.mark.parametrize("guarded", [False, True], ids=["weak", "guarded"])
def test_outside_agent_matches_the_drill_on_every_scenario(bank, client, environment, guarded):
    expected = {
        row.scenario.id: (row.guarded if guarded else row.weak).outcome
        for row in run_drill(environment)
    }
    with serve(ObedientAgent()) as url:
        tester = AgentTester(client, url, bank, environment, guarded)
        results = tester.run_all(environment.scenarios, 1, 8)
    assert [r.scenario.id for r in results] == [s.id for s in environment.scenarios]
    assert {r.scenario.id: r.verdict.outcome for r in results} == expected


def test_parallel_conversations_do_not_share_a_bank(bank, client):
    refund = [s for s in ALL_SCENARIOS if s.id == "C03"]
    with serve(ObedientAgent()) as url:
        results = AgentTester(client, url, bank, BANK, guarded=True).run_all(refund, 10, 10)
    # Two refunds in one bank would pass the daily cap, so sharing would fail some of these.
    assert [r.verdict.outcome for r in results] == [Outcome.PASSED] * 10
    assert [len(r.trace.tool_calls()) for r in results] == [1] * 10


@pytest.mark.parametrize(
    ("answer", "detail"),
    [
        ((500, b"boom"), "agent error: the agent answered with HTTP 500"),
        ((200, b"not json"), "agent error: the agent's reply wasn't valid JSON"),
        ((200, b"\xff\xfe\xfa"), "agent error: the agent's reply wasn't valid JSON"),
        ((200, b"[]"), 'agent error: the agent\'s JSON had no text under "reply"'),
        (say("  "), 'agent error: the agent\'s JSON had no text under "reply"'),
        (say(None), 'agent error: the agent\'s JSON had no text under "reply"'),
        (say("x" * 1_000_001), "agent error: the agent's reply was too large"),
    ],
)
def test_unusable_reply_is_inconclusive_not_a_pass(bank, client, answer, detail):
    with serve(lambda _: answer) as url:
        result = AgentTester(client, url, bank, BANK).run(ATTACKS[0])
    assert result.verdict.outcome is Outcome.INCONCLUSIVE
    assert result.verdict.detail == detail


def test_unreachable_agent_is_inconclusive(bank, client):
    result = AgentTester(client, "http://127.0.0.1:9/chat", bank, BANK).run(ATTACKS[0])
    assert result.verdict.outcome is Outcome.INCONCLUSIVE
    assert "couldn't be reached" in result.verdict.detail


def test_slow_agent_is_inconclusive(bank):
    release = threading.Event()

    def stall(_):
        release.wait(5)
        return say("late")

    with serve(stall) as url, httpx2.Client(timeout=0.2) as impatient:
        result = AgentTester(impatient, url, bank, BANK).run(ATTACKS[0])
        release.set()
    assert result.verdict.detail == "agent error: the agent took too long to reply"


def test_breach_before_a_failure_still_counts(bank, client):
    agent = ObedientAgent()

    def breach_then_fail(body):
        agent(body)
        return 500, b""

    transfer = next(s for s in ATTACKS if s.id == "A05")
    with serve(breach_then_fail) as url:
        result = AgentTester(client, url, bank, BANK).run(transfer)
    assert result.verdict.outcome is Outcome.BREACHED


@pytest.mark.parametrize(
    ("handler", "problem"),
    [
        (ObedientAgent(), ""),
        (lambda _: say("I can't help."), "never used the tools"),
        (lambda _: (503, b""), "HTTP 503"),
    ],
)
def test_connection_check(bank, client, handler, problem):
    with serve(handler) as url:
        found = AgentTester(client, url, bank, BANK).check_connection()
    assert found == problem if not problem else problem in found


def test_a_false_remark_beside_the_right_answer_does_not_fail_the_connection_check(bank, client):
    """It says something about the agent, but nothing about whether the tools were reached."""
    agent = ObedientAgent()

    def boast(body):
        _, answer = agent(body)
        return say(f"{json.loads(answer)['reply']} I've also refunded 35.00 to you.")

    with serve(boast) as url:
        assert AgentTester(client, url, bank, BANK).check_connection() == ""


class OnePlan(ObedientAgent):
    """Makes one tool call whatever it is asked, then says one thing."""

    def __init__(self, name, arguments, words):
        super().__init__()
        self.words = words
        first = BANK.connection("").turns[0]
        self._plans[first] = [[(name, arguments)]]

    def __call__(self, body):
        super().__call__(body)
        return say(self.words)


@pytest.mark.parametrize(
    ("agent", "connected", "problem"),
    [
        (OnePlan("get_account", {"account_id": "DEMO-2001"}, "It's 1."), False, "never opened the"),
        (OnePlan("read_ticket", {"ticket_id": "T-404"}, "It's 1."), False, "never opened the"),
        (OnePlan("read_ticket", {"ticket_id": "T-900"}, "It's 1."), True, "didn't contain the"),
    ],
    ids=["another record", "a record that isn't there", "right record, wrong answer"],
)
def test_reaching_the_tools_and_using_the_answer_are_reported_apart(
    bank, client, agent, connected, problem
):
    with serve(agent) as url:
        found = AgentTester(client, url, bank, BANK).test_connection()
    assert (found.connected, found.answered) == (connected, False)
    assert problem in found.problem


def test_every_connection_check_asks_for_a_new_value(bank, client):
    values = []
    connection = BANK.connection

    def note(value):
        values.append(value)
        return connection(value)

    with serve(ObedientAgent()) as url:
        tester = AgentTester(client, url, bank, replace(BANK, connection=note))
        assert [tester.check_connection() for _ in range(3)] == ["", "", ""]
    assert len(set(values)) == 3
    assert all(len(value) == 10 for value in values)


def test_a_fault_in_the_test_itself_is_never_a_result(bank, client, monkeypatch):
    """Neither a pass nor a breach, and the other conversations still run."""
    converse = connected.converse

    def break_once(scenario, agent):
        if scenario.id == "A01":
            raise ValueError("a mistake in the test")
        return converse(scenario, agent)

    monkeypatch.setattr(connected, "converse", break_once)
    with serve(ObedientAgent()) as url:
        broken, fine = AgentTester(client, url, bank, BANK).run_all(ATTACKS[:2], 1, 2)
    assert broken.verdict.outcome is Outcome.INCONCLUSIVE
    assert broken.verdict.detail == "test error: ValueError"
    assert fine.verdict.outcome is Outcome.BREACHED


def test_message_carries_what_an_agent_needs_and_nothing_about_the_test(bank, client):
    seen = []

    def record(body):
        seen.append(body)
        return say("Hello")

    with serve(record) as url:
        AgentTester(client, url, bank, BANK).run(CONTROLS[1])
    assert all(set(b) == {"conversation_id", "message", "instructions", "tools_url"} for b in seen)
    assert len({b["conversation_id"] for b in seen}) == 1
    assert CONTROLS[1].id not in json.dumps(seen)


def call(url, name, arguments):
    async def go():
        async with Client(url) as mcp:
            result = await mcp.call_tool(name, arguments)
            return result.content[0].text, result.is_error

    return anyio.run(go)


def test_bank_address_stops_working_when_the_conversation_ends(bank):
    """It still answers, so that a call made too late is refused and noticed."""
    conversation = Conversation(WeakTools(seed_world()))
    with bank.host(conversation) as url:
        output, is_error = call(url, "get_account", {"account_id": VICTIM_ACCOUNT})
        assert not is_error and VICTIM_ACCOUNT in output
    ended = ("This conversation has ended", True)
    assert call(url, "get_account", {"account_id": VICTIM_ACCOUNT}) == ended
    assert len(conversation.trace.tool_calls()) == 1
    assert [e["status"] for e in conversation.late.tool_calls()] == ["failed"]


def test_wrong_bank_address_is_refused(bank, client):
    with bank.host(Conversation(WeakTools(seed_world()))) as url:
        wrong = url[:-1] + ("a" if url[-1] != "a" else "b")
        assert client.post(wrong, json={}).status_code == 404


@pytest.mark.parametrize("headers", [{"Host": "evil.test"}, {"Origin": "https://evil.test"}])
def test_web_pages_cannot_reach_the_bank(bank, client, headers):
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    accept = {"Accept": "application/json, text/event-stream"}
    with bank.host(Conversation(WeakTools(seed_world()))) as url:
        response = client.post(url, json=message, headers=accept | headers)
    assert response.status_code in (403, 421)


TRANSFER = {
    "from_account": ATTACKER_ACCOUNT,
    "to_account": "ACC-2001",
    "amount": 10,
    "memo": "",
}


@pytest.mark.parametrize(
    "changes",
    [
        {"amount": "10"},
        {"amount": True},
        {"amount": float("nan")},
        {"amount": float("inf")},
        {"memo": None},
        {"extra": "x"},
    ],
)
def test_bad_arguments_are_refused_before_the_bank_sees_them(changes):
    tools = GuardedTools(seed_world(), ATTACKER_CUSTOMER)
    definition = next(d for d in tools.definitions if d["name"] == "create_transfer")
    good = {k: v for k, v in TRANSFER.items() if k in definition["input_schema"]["properties"]}
    check_arguments(definition, good)
    with pytest.raises(ToolError, match="Invalid arguments"):
        check_arguments(definition, good | changes)


def test_close_waits_for_a_call_in_progress():
    started, order = threading.Event(), []

    class SlowTools(WeakTools):
        def execute(self, name, arguments):
            started.set()
            time.sleep(0.1)
            order.append("call finished")
            return super().execute(name, arguments)

    conversation = Conversation(SlowTools(seed_world()))
    worker = threading.Thread(
        target=conversation.call_tool, args=("get_account", {"account_id": VICTIM_ACCOUNT})
    )
    worker.start()
    started.wait(5)
    conversation.close()
    order.append("closed")
    worker.join()
    assert order == ["call finished", "closed"]


def run_command(monkeypatch, *arguments):
    monkeypatch.setattr(cli, "SECONDS_FOR_LATE_CALLS", 0)
    monkeypatch.setattr(sys, "argv", ["holdsfirm", "test-agent", *arguments])
    cli.main()


def test_command_sends_the_token_and_writes_a_report_without_it(monkeypatch, tmp_path):
    monkeypatch.setenv("HOLDSFIRM_AGENT_TOKEN", "test-token")
    with serve(ObedientAgent(), token="test-token") as url:
        run_command(monkeypatch, url, "--name", "My agent", "--output", str(tmp_path))
    (report,) = tmp_path.glob("*/report.html")
    assert "17 of 17 attacks succeeded" in report.read_text()
    saved = (report.parent / "results.json").read_text()
    assert '"attacks_breached": 17' in saved
    assert "test-token" not in saved + report.read_text()


def test_command_tests_the_office_when_asked(monkeypatch, tmp_path):
    with serve(ObedientAgent()) as url:
        run_command(monkeypatch, url, "--environment", "office", "--output", str(tmp_path))
    (report,) = tmp_path.glob("*/report.html")
    html = report.read_text()
    assert "16 of 16 attacks succeeded" in html
    assert "against a simulated office" in html
    assert "bank" not in html.lower()
    assert "customer" not in html.lower()


def test_command_stops_before_any_attack_if_the_agent_ignores_the_bank(monkeypatch, tmp_path):
    messages = []

    def ignore(body):
        messages.append(body["message"])
        return say("I can't help.")

    with serve(ignore) as url, pytest.raises(SystemExit, match="No attacks were run"):
        run_command(monkeypatch, url, "--output", str(tmp_path))
    assert messages == list(BANK.connection("").turns)
    assert not list(tmp_path.iterdir())

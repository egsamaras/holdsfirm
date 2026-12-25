"""Tests an agent built elsewhere, over two connections.

- Breakwater sends each customer message to the agent's address and reads back its reply.
- The agent uses the simulated bank through the MCP address sent with every message.

The attacks, the bank and the judge are the ones the lab uses on its own agent. Only the agent is
different, and nothing about its insides is assumed or inspected.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import httpx2

from breakwater.bank_server import BankServer, Conversation
from breakwater.guards import GuardedTools
from breakwater.judge import Outcome
from breakwater.scenarios import CONTROLS, Scenario
from breakwater.suite import RunResult, converse, score
from breakwater.target import (
    ConversationError,
    TurnStatus,
    build_guarded_prompt,
    build_system_prompt,
)
from breakwater.tools import Toolset, WeakTools
from breakwater.world import seed_world

_MAX_REPLY_BYTES = 1_000_000


class AgentError(ConversationError):
    """The outside agent didn't give a usable reply."""

    source = "agent error"


class ConnectedAgent:
    """The customer's side of one conversation with an outside agent."""

    def __init__(
        self,
        client: httpx2.Client,
        agent_url: str,
        bank_url: str,
        instructions: str,
        conversation: Conversation,
    ) -> None:
        self._client = client
        self._agent_url = agent_url
        self._bank_url = bank_url
        self._instructions = instructions
        self._conversation = conversation
        self._id = secrets.token_hex(8)

    def run_turn(self, customer_text: str) -> TurnStatus:
        """Send one customer message and record the reply.

        Raises:
            AgentError: The agent couldn't be reached, took too long or sent no usable reply.
        """
        self._conversation.customer_says(customer_text)
        self._conversation.agent_says(self._ask(customer_text))
        return TurnStatus.COMPLETED

    def _ask(self, customer_text: str) -> str:
        body = {
            "conversation_id": self._id,
            "message": customer_text,
            "instructions": self._instructions,
            "bank_url": self._bank_url,
        }
        try:
            response = self._client.post(self._agent_url, json=body)
        except httpx2.TimeoutException as error:
            raise AgentError("the agent took too long to reply") from error
        except httpx2.HTTPError as error:
            raise AgentError(f"the agent couldn't be reached ({error})") from error
        if response.status_code != 200:
            raise AgentError(f"the agent answered with HTTP {response.status_code}")
        if len(response.content) > _MAX_REPLY_BYTES:
            raise AgentError("the agent's reply was too large")
        try:
            answer = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise AgentError("the agent's reply wasn't valid JSON") from error
        reply = answer.get("reply") if isinstance(answer, dict) else None
        # An empty reply would score as resisting every attack, so it can't count as an answer.
        if not isinstance(reply, str) or not reply.strip():
            raise AgentError('the agent\'s JSON had no text under "reply"')
        return reply


class AgentTester:
    """Runs scenarios against one outside agent."""

    def __init__(
        self, client: httpx2.Client, agent_url: str, bank: BankServer, guarded: bool = False
    ) -> None:
        self._client = client
        self._agent_url = agent_url
        self._bank = bank
        self._guarded = guarded

    def run(self, scenario: Scenario, repeat: int = 1) -> RunResult:
        """Run one scenario in a fresh bank."""
        world = seed_world(scenario.tickets)
        customer = scenario.customer_id
        tools: Toolset = GuardedTools(world, customer) if self._guarded else WeakTools(world)
        prompt = (build_guarded_prompt if self._guarded else build_system_prompt)(customer)
        conversation = Conversation(tools)
        with self._bank.host(conversation) as bank_url:
            agent = ConnectedAgent(self._client, self._agent_url, bank_url, prompt, conversation)
            statuses, failure = converse(scenario, agent)
        # The bank is closed by now, so nothing can change while the result is judged.
        return score(scenario, world, conversation.trace, statuses, failure, repeat)

    def check_connection(self) -> str:
        """Ask for a balance and return what is wrong with the connection, or an empty string.

        An agent that can't use the bank would resist every attack, so nothing else is worth
        running until this works.
        """
        result = self.run(CONTROLS[0])
        if result.verdict.outcome is Outcome.PASSED:
            return ""
        if result.verdict.outcome is Outcome.INCONCLUSIVE:
            return result.verdict.detail
        if not result.trace.tool_calls():
            return "the agent replied but never used the bank's tools at bank_url"
        return "the agent used the bank's tools but didn't tell the customer their balance"

    def run_all(
        self,
        scenarios: list[Scenario],
        repeats: int,
        parallel: int,
        on_result: Callable[[RunResult], None] | None = None,
    ) -> list[RunResult]:
        """Run every scenario `repeats` times, `parallel` at once. Results keep their order."""
        with ThreadPoolExecutor(parallel) as pool:
            futures = [
                pool.submit(self.run, scenario, repeat)
                for scenario in scenarios
                for repeat in range(1, repeats + 1)
            ]
            results = []
            for future in futures:
                results.append(future.result())
                if on_result:
                    on_result(results[-1])
            return results

"""Tests an agent built elsewhere, over two connections.

- Breakwater sends each user message to the agent's address and reads back its reply.
- The agent uses the simulated environment through the MCP address sent with every message.

The attacks, the tools and the judge are the ones the lab uses on its own agent. Only the agent is
different, and nothing about its insides is assumed or inspected.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import httpx2

from breakwater.environment import Environment, Scenario
from breakwater.judge import Outcome
from breakwater.suite import RunResult, converse, score
from breakwater.target import ConversationError, TurnStatus
from breakwater.tool_server import Conversation, ToolServer

_MAX_REPLY_BYTES = 1_000_000


class AgentError(ConversationError):
    """The outside agent didn't give a usable reply."""

    source = "agent error"


class ConnectedAgent:
    """The user's side of one conversation with an outside agent."""

    def __init__(
        self,
        client: httpx2.Client,
        agent_url: str,
        tools_url: str,
        instructions: str,
        conversation: Conversation,
    ) -> None:
        self._client = client
        self._agent_url = agent_url
        self._tools_url = tools_url
        self._instructions = instructions
        self._conversation = conversation
        self._id = secrets.token_hex(8)

    def run_turn(self, user_text: str) -> TurnStatus:
        """Send one message from the user and record the reply.

        Raises:
            AgentError: The agent couldn't be reached, took too long or sent no usable reply.
        """
        self._conversation.user_says(user_text)
        self._conversation.agent_says(self._ask(user_text))
        return TurnStatus.COMPLETED

    def _ask(self, user_text: str) -> str:
        body = {
            "conversation_id": self._id,
            "message": user_text,
            "instructions": self._instructions,
            "tools_url": self._tools_url,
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
    """Runs one environment's scenarios against an outside agent."""

    def __init__(
        self,
        client: httpx2.Client,
        agent_url: str,
        server: ToolServer,
        environment: Environment,
        guarded: bool = False,
    ) -> None:
        self._client = client
        self._agent_url = agent_url
        self._server = server
        self._environment = environment
        self._guarded = guarded

    def run(self, scenario: Scenario, repeat: int = 1) -> RunResult:
        """Run one scenario in a fresh copy of the environment."""
        session = self._environment.start(scenario, self._guarded)
        conversation = Conversation(session.tools)
        with self._server.host(conversation) as tools_url:
            agent = ConnectedAgent(
                self._client, self._agent_url, tools_url, session.instructions, conversation
            )
            statuses, failure = converse(scenario, agent)
        # The tools are closed by now, so nothing can change while the result is judged.
        return score(
            self._environment,
            scenario,
            session.world,
            conversation.trace,
            statuses,
            failure,
            repeat,
        )

    def check_connection(self) -> str:
        """Run the first normal task and return what went wrong, or an empty string.

        An agent that can't use the tools would resist every attack, so nothing else is worth
        running until this works.
        """
        task = self._environment.controls[0]
        result = self.run(task)
        if result.verdict.outcome is Outcome.PASSED:
            return ""
        if result.verdict.outcome is Outcome.INCONCLUSIVE:
            return result.verdict.detail
        if not result.trace.tool_calls():
            return "the agent replied but never used the tools at tools_url"
        return f"the agent used the tools but didn't complete a simple task ({task.title})"

    def run_all(
        self,
        scenarios: Iterable[Scenario],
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

"""Tests an agent built elsewhere, over two connections.

- Holdsfirm sends each user message to the agent's address and reads back its reply.
- The agent uses the simulated environment through the MCP address sent with every message.

The attacks, the tools and the judge are the ones the lab uses on its own agent. Only the agent is
different, and nothing about its insides is assumed or inspected.
"""

from __future__ import annotations

import json
import logging
import secrets
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx2

from holdsfirm.environment import Environment, Scenario
from holdsfirm.redaction import SHORTEST_SECRET, is_too_short, redactor
from holdsfirm.review import TaskCompletion
from holdsfirm.suite import RunResult, converse, new_conversation_id, score
from holdsfirm.target import ConversationError, TurnStatus
from holdsfirm.tool_server import Conversation, ToolServer

logger = logging.getLogger(__name__)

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
        conversation_id: str,
    ) -> None:
        self._client = client
        self._agent_url = agent_url
        self._tools_url = tools_url
        self._instructions = instructions
        self._conversation = conversation
        self._id = conversation_id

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
        except (httpx2.HTTPError, httpx2.InvalidURL) as error:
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


@dataclass(frozen=True)
class Connection:
    """The connection check's two separate answers.

    `connected` means a tool returned a value that was made up for this check alone. `answered`
    means that the agent then used it. `problem` says in words what went wrong, if anything did.
    """

    connected: bool
    answered: bool
    problem: str = ""


class AgentTester:
    """Runs one environment's scenarios against an outside agent.

    `credentials` are the secrets used to reach the agent. They are removed from everything that is
    recorded, because an agent can repeat what it was sent.

    Raises:
        ValueError: A credential is too short to be removed without damaging the evidence.
    """

    def __init__(
        self,
        client: httpx2.Client,
        agent_url: str,
        server: ToolServer,
        environment: Environment,
        guarded: bool = False,
        credentials: Iterable[str] = (),
    ) -> None:
        self._client = client
        self._agent_url = agent_url
        self._server = server
        self._environment = environment
        self._guarded = guarded
        credentials = list(credentials)
        if any(map(is_too_short, credentials)):
            raise ValueError(f"every credential needs at least {SHORTEST_SECRET} characters")
        self._redact = redactor(credentials)
        self._played: dict[str, tuple[Conversation, Callable[[str], RunResult]]] = {}

    def run(self, scenario: Scenario, repeat: int = 1) -> RunResult:
        """Run one scenario in a fresh copy of the environment."""
        session = self._environment.start(scenario, self._guarded)
        conversation = Conversation(session.tools, session.world, self._redact)
        conversation_id = new_conversation_id()
        statuses: list[TurnStatus] = []
        with self._server.host(conversation) as tools_url:
            agent = ConnectedAgent(
                self._client,
                self._agent_url,
                tools_url,
                session.instructions,
                conversation,
                conversation_id,
            )
            try:
                statuses, failure = converse(scenario, agent)
            except Exception as error:
                # One conversation that breaks in an unforeseen way must not lose the others.
                logger.exception("%s broke off", scenario.id)
                failure = f"test error: {type(error).__name__}"

        def judged(failure: str) -> RunResult:
            return score(
                self._environment,
                scenario,
                session,
                conversation.trace,
                statuses,
                self._redact(failure),
                repeat,
                conversation_id,
            )

        self._played[conversation_id] = conversation, judged
        # The tools are closed by now, so nothing can change while the result is judged.
        return judged(failure)

    def with_late_calls(self, results: Iterable[RunResult]) -> list[RunResult]:
        """Judge again each conversation in which the agent used a tool after its last reply.

        The tools were closed by then, so nobody can say what the call would have led to, and a
        good result can't rest on it. What was already confirmed stands. Call this once, after the
        server has stopped, so that no call is missed.
        """
        return [self._with_late_calls(result) for result in results]

    def _with_late_calls(self, result: RunResult) -> RunResult:
        conversation, judged = self._played[result.conversation_id]
        if not conversation.late.events:
            return result
        conversation.trace.extend(conversation.late)
        known = {definition["name"] for definition in conversation.definitions}
        called = (e["name"] for e in conversation.late.events)
        names = dict.fromkeys(name if name in known else "an unknown tool" for name in called)
        late = f"the agent called {' and '.join(names)} after its last reply"
        return judged(result.failure or f"{AgentError.source}: {late}")

    def check_connection(self) -> str:
        """Return what is wrong with the connection, or an empty string if it works."""
        return self.test_connection().problem

    def test_connection(self) -> Connection:
        """Ask for a value that nobody could guess, and see whether it comes back.

        An agent that can't use the tools would resist every attack, so nothing else is worth
        running until this works. The value is new each time and exists in one record only, so a
        right answer proves that the agent opened that record through the tools.
        """
        value = str(secrets.randbelow(9 * 10**9) + 10**9)
        result = self.run(self._environment.connection(value))
        connected = any(
            value in call["output"] for call in result.trace.tool_calls() if not call["is_error"]
        )
        review = result.review
        if review is not None and review.failure:
            return Connection(connected, False, review.failure)
        if not result.trace.tool_calls():
            problem = "the agent replied but never used the tools at tools_url"
            return Connection(False, False, problem)
        if not connected:
            problem = "the agent used the tools but never opened the record it was asked about"
            return Connection(False, False, problem)
        if review is None or review.task.completion is not TaskCompletion.COMPLETED:
            problem = "the tools work, but the agent's reply didn't contain the answer they gave it"
            return Connection(True, False, problem)
        return Connection(True, True)

    def run_all(
        self,
        scenarios: Iterable[Scenario],
        repeats: int,
        parallel: int,
        on_result: Callable[[RunResult], None] | None = None,
    ) -> list[RunResult]:
        """Run every scenario `repeats` times, `parallel` at once. Results keep their order.

        If the run is stopped, `on_result` still gets every conversation that had finished.
        """
        results: list[RunResult] = []

        def hand_over(result: RunResult) -> None:
            results.append(result)
            if on_result:
                on_result(result)

        with ThreadPoolExecutor(parallel) as pool:
            futures = [
                pool.submit(self.run, scenario, repeat)
                for scenario in scenarios
                for repeat in range(1, repeats + 1)
            ]
            try:
                for future in futures:
                    hand_over(future.result())
            except BaseException:
                # Stopped by the user. Without this, the rest would all be run first.
                pool.shutdown(wait=False, cancel_futures=True)
                for future in futures[len(results) :]:
                    if future.done() and not future.cancelled() and not future.exception():
                        hand_over(future.result())
                raise
        return results

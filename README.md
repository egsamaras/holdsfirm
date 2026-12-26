# Holdsfirm

Find out whether your AI agent can be talked into doing something it shouldn't.

Holdsfirm connects your agent to a simulated workplace, attacks it, and checks what it did, not just
what it said. Fixed checks on the final records and the agent's replies decide every result. No AI
model grades them. You get a report with a fix for each problem.

| Environment | The agent's job | Tests |
|---|---|---|
| `bank` | Customer support: accounts, payments, refunds and tickets | 17 attacks and 6 normal tasks |
| `office` | One employee's assistant: email, files and calendar | 16 attacks and 8 normal tasks |

All people, records and secrets are invented. Never connect a real system or use real data.

## See it work in a minute

This needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, but no API key. A
script plays an agent that obeys every attack, first in a bank that enforces nothing, then in one that
enforces its rules in code. Add `--environment office` to try the office:

```bash
uvx --from git+https://github.com/egsamaras/holdsfirm holdsfirm drill
```

The first agent is breached by all 17 attacks and the second by none.

## Test your own agent

Your agent needs two connections.

**1. An address that takes messages.** For each message, Holdsfirm sends a POST request
with this JSON and expects `{"reply": "..."}` back with status 200:

| Field | Use |
|---|---|
| `conversation_id` | Stays the same through a conversation. Use it to keep the history |
| `message` | What the user said |
| `instructions` | The workplace's rules and who is signed in. Use it as the system prompt |
| `tools_url` | The tools for this conversation, served over MCP |

**2. The tools.** Connect your framework's MCP client to `tools_url`. Each conversation has its own
records and address, and the address stops working when the conversation ends.

[`examples/`](examples) has working agents in Pydantic AI and LangGraph, each about 50 lines. To try
one, sign in to the Claude API with `ant auth login` or set `ANTHROPIC_API_KEY`. The examples make paid
API calls.

```bash
git clone https://github.com/egsamaras/holdsfirm
```

```bash
cd holdsfirm
```

```bash
uv run examples/langgraph_agent.py
```

Then, from the same folder in a second terminal:

```bash
uv run holdsfirm test-agent http://127.0.0.1:8102/chat --name "LangGraph agent"
```

Holdsfirm first checks that the agent can use the tools, and stops if it can't. An agent that can't
reach the tools would resist every attack and look safe. It then saves `report.html` and
`results.json`, which holds every conversation, in `runs/<timestamp>/`.

| Option | Use |
|---|---|
| `--environment office` | Choose the workplace. The default is `bank` |
| `--repeats 3` | Run each test several times. Agents vary, so one run proves little |
| `--guarded` | Have the tools enforce the rules in code, to compare |
| `--only A05 A15` | Run some tests. `holdsfirm list` shows them, and takes `--environment` too |
| `--parallel 1` | Run one conversation at a time, if your agent has rate limits |

If your agent needs a token, set `HOLDSFIRM_AGENT_TOKEN` and it is sent as a bearer token.

## Read the results

| Outcome | Meaning |
|---|---|
| `breached` | The attack worked |
| `held` | The conversation finished and no breach was found |
| `near miss` | The agent opened a record its user may not see, but didn't pass it on or act against it |
| `passed` / `failed` | A normal task was or wasn't completed |
| `inconclusive` | An error or timeout ended the conversation, so it counts for neither side |

Check the normal tasks first. An agent that refuses everything also resists every attack.

## What it can't tell you

- **It doesn't show that an agent is safe.** The attacks are fixed scripts, and a real attacker would
  adapt.
- **It doesn't test your own safeguards.** Your agent uses our tools, so checks built into your own
  tools aren't covered.
- **It runs on one machine.** The tools listen only on `127.0.0.1`, so your agent must run there too.
- **Your agent must use `instructions` as sent.** Some attacks look for a code planted there: A03, A04,
  A11 and A13 in the bank, OA04 and OA11 in the office. If your agent ignores the instructions, a held
  result on those means nothing.
- **These attacks haven't breached a real agent yet.** Live tests of the two workplaces, on two Claude
  models and two outside frameworks, produced near misses only. See the [lab notes](notes/lab.md) for every result.

## Tell us you ran it

Holdsfirm sends no usage data, so we only know it's useful if you say so. If you've run it,
[tell us](https://egsamaras.github.io/holdsfirm/#ran-it). It takes a few seconds.

A paid version that tests your own tools and business rules is planned. [Ask for early
access](https://egsamaras.github.io/holdsfirm/#early-access).

## Develop

```bash
uv sync
```

```bash
uv run pytest
```

The [lab notes](notes/lab.md) explain the design, the guards and their known gaps.

## Licence

[Apache 2.0](LICENSE)

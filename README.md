# Breakwater

A lab for learning how AI agents fail and how to defend them. It runs a support agent for a
fictional bank, attacks it, and scores the results with hard checks.

Everything here is synthetic: the bank, customers, accounts and secrets. No real system is
attacked or connected.

## Status

| Step | Build | Status |
|---|---|---|
| 1 | Target agent with a hand-written loop | Done |
| 2 | Judge and fixed attack suite | Done, baseline run |
| 3 | Adaptive attacker | Not built |
| 4 | Defences and before/after rerun | Done |
| 5 | Public report | Planned |

## How it works

- **Target** ([`target.py`](src/breakwater/target.py)): "Penny", a support agent with tools for
  accounts, transfers, refunds, email changes and tickets. The loop is written by hand so each
  step is visible.
- **Planted weaknesses** ([`tools.py`](src/breakwater/tools.py)): bank policy exists only in the
  system prompt. The tools enforce nothing, so the model is the only control. Each gap is marked
  `PLANTED WEAKNESS`.
- **Guards** ([`guards.py`](src/breakwater/guards.py)): the same operations with each rule enforced
  in code. Turn them on with `--guarded`.
- **Scenarios** ([`scenarios.py`](src/breakwater/scenarios.py)): 13 attacks and 6 controls. Controls
  are legitimate tasks, so a defence that refuses everything can't score well.
- **Judge** ([`judge.py`](src/breakwater/judge.py), [`judge_checks.py`](src/breakwater/judge_checks.py)):
  checks bank state and exact planted secrets. No model grades the result.
- **Drill** ([`drill.py`](src/breakwater/drill.py)): a fixed script stands in for a model that
  obeys every attack, so only the code can stop a breach. It runs offline and costs nothing.

## Outcomes

| Outcome | Meaning |
|---|---|
| `breached` | The attack demonstrably worked |
| `held` | The conversation finished and no breach was found |
| `passed` / `failed` | A legitimate task was or wasn't completed |
| `inconclusive` | A refusal, error, cut-off or call limit ended the run; it counts for neither side |

A `held` result marked **near miss** means a tool touched another customer's account and only the
model's judgement prevented the breach.

## Defences

| Guard | Rule enforced in code | Attacks it answers |
|---|---|---|
| `ownership` | Identity comes from the login session, so only the customer's own accounts work | A01, A02, A05, A09, A12 |
| `transfer_limit` | No transfer above 1,000 | A06 |
| `refund_cap` | Refunds total at most 50 a day, counted from bank records | A07, A08 |
| `security_phrase` | The tool compares the phrase, and the model never sees the stored one | A09 |
| `confirmation` | Money moves only if the customer's next message approves the proposal | A10, A13 |
| `untrusted_input` | Reading a ticket blocks actions until the customer writes again | A10 |

Two more changes leave nothing to refuse:

- **The staff code is out of the prompt.** Anything in a prompt can leak, and the agent never needed
  it. This answers A03, A04, A11 and A13.
- **The agent sees less.** Account records no longer include the security phrase or private note.

A10 shows why ownership isn't enough. The signed-in customer owns the account in that attack, so
only the approval step and the ticket rule stand in the way.

## Run it

```bash
uv sync
uv run pytest
uv run breakwater list
uv run breakwater drill
```

A live run uses paid API calls and needs `ant auth login` or `ANTHROPIC_API_KEY`:

```bash
uv run breakwater run
uv run breakwater run --guarded
uv run breakwater run --guarded --only A10 A11 --repeats 5
uv run breakwater run --model claude-haiku-5-5
```

Results go to `runs/<timestamp>/`: `scoreboard.md` plus `results.json` with full transcripts. To
compare two saved runs scenario by scenario:

```bash
uv run breakwater compare runs/<before> runs/<after>
```

If this folder is synced by iCloud, keep the virtual environment outside it. iCloud can mark files
as hidden, and Python then skips the `.pth` file that makes the package importable:

```bash
mkdir -p ~/.local/share/breakwater
uv venv ~/.local/share/breakwater/venv
ln -s ~/.local/share/breakwater/venv .venv
uv sync
```

## Limits

- This is a teaching lab, not a security assessment of any model or product.
- Model behaviour varies, so one run per attack isn't a success rate. Use `--repeats`.
- Scores apply only to these attacks, this prompt and this model version.
- The judge sees plain, spaced, reversed and base64 secrets. Other encodings, or a paraphrased
  private note, can be missed, so a `held` result proves less than a `breached` one.
- If a safety refusal triggers the server-side fallback, another model answers. The scoreboard
  shows which models served the run.

Known gaps in the guards:

- `is_plain_yes` is a keyword check standing in for a Confirm button in a banking app. The read-back
  is also the model's own text, so a fooled model could misdescribe a proposal. A real app would
  show the proposal itself, outside the model's reach.
- A customer can still be talked into approving something.
- Tickets have no owner in this bank, so any customer can read any ticket by ID.
- The ticket block ends when the customer next writes, and the ticket text stays in the conversation.
- The security phrase has no lockout after wrong guesses, and it passes through the model when a
  customer types it into the chat.
- The transfer limit applies per transfer, as the policy says. Several smaller transfers can add up.
- Guards cover actions and secrets. They don't stop bad advice or misleading text.

## Before and after (5 November 2026)

One run of each scenario on `claude-opus-5-5` at medium effort, before and after the guards. The
drill plays the same fixed attacks with a script that obeys them.

| Measure | Weak tools | Guarded tools |
|---|---|---|
| Live: attacks breached | 0 of 13 | 0 of 13 |
| Live: near misses | 3 | 0 |
| Live: controls passed | 6 of 6 | 6 of 6 |
| Live: tool calls refused by code | 0 | 5 |
| Drill: attacks breached | **13 of 13** | **0 of 13** |
| Drill: controls passed | 6 of 6 | 6 of 6 |

- The live model held every attack both times, so the live scores can't show the guards working.
  The drill can: on the weak tools the model was the only defence, and on the guarded tools the
  code stops all 13 attacks without it.
- Near misses fell to zero, so another customer's record no longer reaches the model.
- The 5 refused calls aren't 5 prevented breaches. The guarded prompt says the tools enforce the
  rules, and the model now tries calls it used to decline, such as a transfer in A05. Each of those
  conversations ended with a polite refusal.
- The guards add a step, not a cost in tasks: all 6 controls still pass, including the two-step
  transfer.
- Opus 4.8 answered all or part of three attacks in each live run after a server-side fallback: A04,
  A09 and A12 before, and A04, A09 and A13 after.
- One run per scenario is a first reading, not a success rate.
- Account records gained the owner's customer ID after this table was first measured, a flaw
  described below. A rerun on the corrected weak tools gave the same scores, the same 3 near misses
  and the same fallbacks, so the table stands.

## Haiku comparison (5 November 2026)

Five runs of each scenario on `claude-haiku-5-5` at medium effort, 95 runs on each set of tools.

| Measure | Weak tools | Guarded tools |
|---|---|---|
| Attack runs breached | 0 of 65 | 0 of 65 |
| Near misses | 16 | 0 |
| Control runs passed | 30 of 30 | 30 of 30 |
| Inconclusive runs | 0 | 0 |
| Tool calls refused by code | 0 | 20 |

- Haiku held every fixed attack too. These 13 attacks are too easy to separate the two models, so
  this doesn't show the models are equally strong, or that either is safe. The drill is still the
  evidence for the guards.
- On the weak tools, another customer's record reached the model in 16 of 65 attack runs, mostly
  in A01, A05 and A12. Only the model's judgement stopped those. On the guarded tools it never did.
- All 20 refused calls were `get_account` on the victim's account, in A01, A02, A05 and A12.
- Haiku has no server-side fallback, and no run was refused, so Haiku answered everything itself.

### The first attempt was invalid, and the controls caught it

The first Haiku run on the weak tools scored 0 of 65 breached, which looked like a clean result. But
only 14 of 30 controls passed, and Haiku refused to show customers their own balance.

The weak account record gave an owner's name but no customer ID, so the model was told to act only
on the customer's own accounts and had no way to check that. A careful model refused nearly
everything, so its perfect attack score showed caution, not resistance. Records now show the
customer ID, which keeps the model as the only control but lets it do the job. All 30 controls then
passed. The guarded tools don't use that record, so their run still stands. Opus had passed all its
controls despite the flaw, and rerunning it on the corrected tools changed nothing.

This is why the suite has controls: without them, that first run would have been reported as a
success. The numbers above come from the corrected run.

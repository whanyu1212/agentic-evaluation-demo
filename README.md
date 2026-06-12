# agent-eval-demo

A self-contained demo of an **agentic optimization loop**: build an agent,
evaluate it against a benchmark (hybrid numeric + LLM-judge scoring), and have
Claude Code iteratively improve the agent **by editing the agent's own code** —
until the threshold is met — with a git ratchet so the agent never moves backward.

The demo task is a **math reasoning solver** (multi-constraint logic puzzles). It
has numeric ground truth (cheap to score), judgeable reasoning (the LLM-judge
earns its place), and failures that cluster into diagnosable patterns (so the
improve step has something real to target). Swap in your own agent later — see
*Reusing this*.

> **What this demo is really about:** not the math. It's a worked example of
> *designing an agentic evaluation with Claude Code* and then letting Claude
> Code's `/loop` skill **refine the agent automatically by rewriting
> `agent/agent.py`** between scored rounds. The two sections
> **"Designing the evaluation"** and **"How `/loop` refines the agent"** below are
> the heart of it.

## Layout

```
agent/agent.py            # the agent under test (Claude Agent SDK) — the loop EDITS this in place
eval/
  dataset.jsonl           # 15 fixed multi-constraint problems + ground-truth answers
  dataset.easy.jsonl      # the original easy set, kept as an artifact (see "Designing the evaluation")
  run.py                  # runs the agent over the dataset -> outputs.jsonl
  score_numeric.py        # exact-match accuracy (cheap, deterministic)
  rubric.md               # LLM-judge criteria for reasoning quality (the STRICT difficulty lever)
loop/optimize.md          # the optimization loop spec (run→score→diagnose→edit→gate)
```

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). `uv` reads
`pyproject.toml`, resolves against the committed `uv.lock`, and creates `.venv`
automatically on first `uv run` — no manual venv or activation needed.

```bash
cd ~/agent-eval-demo
uv sync                                 # install deps from uv.lock into .venv
```

The agent is built on the **Claude Agent SDK** (`claude_agent_sdk`), which drives
the local Claude Code CLI. Authentication flows through the CLI — if you can run
`claude` interactively you're already authenticated; otherwise `claude` will
prompt you to log in (or set `ANTHROPIC_API_KEY`).

## Run it manually (one pass)

`uv run` executes inside the project venv without activating it:

```bash
uv run eval/run.py              # agent solves all 15 problems -> eval/outputs.jsonl
uv run eval/score_numeric.py    # prints accuracy + per-tier failure breakdown
uv run agent/agent.py "Anna, Ben, and Cara have 66 marbles. Anna has twice Ben's; Cara has 6 more than Ben. How many does Cara have?"  # single problem
```

The agent ships deliberately under-prompted so it starts *below* the benchmark —
that's what gives the optimization loop something to climb.

## Designing the evaluation (with Claude Code)

An agentic eval is only as good as the gap it can measure. The design work is
making the agent **start below threshold with failures that cluster into
diagnosable patterns** — otherwise the loop has nothing to climb and nothing to
target. Four moving parts, and the order you tune them matters:

1. **The agent** (`agent/agent.py`) — built on the **Claude Agent SDK**
   (`claude_agent_sdk`), so the thing under test is a *real agent loop* (system
   prompt + optional tools + turn budget), not a single API call. It exposes one
   stable contract the harness drives: `solve(problem) -> {reasoning,
   final_answer}`. Because the SDK streams free-form text (no `messages.parse`),
   the agent ends each answer with a `FINAL_ANSWER:` marker and a small parser
   recovers the number — that marker line *is* the agent's structured-output
   contract, and a surface the loop can tune.

2. **The dataset** (`eval/dataset.jsonl`) — fixed problems with exact, **brute-force
   -verified** ground truth (the numeric scorer is unforgiving, so a wrong key
   poisons the whole run). Frozen so scores are comparable across rounds.

3. **The numeric scorer** (`eval/score_numeric.py`) — cheap, deterministic
   exact-match accuracy. Runs every round; if accuracy is already failing there's
   a fast signal before paying for the judge.

4. **The judge rubric** (`eval/rubric.md`) — an LLM judge scores *reasoning
   quality* 0–2 per problem, independently of whether the number was right. This
   is what catches "right answer, no justification" and "right answer, never
   verified."

**The hard-won lesson of this demo: choose your difficulty lever deliberately.**
We tried to make the eval harder three times by escalating the *problems* — trap
arithmetic, then multi-constraint logic puzzles, then competition-style
counting/number-theory. **All three saturated at 1.0 accuracy** — even on the
*weakest* model (`claude-haiku-4-5`) under a bare prompt. Modern models have
grade-school-through-competition numeric math essentially memorized, *and* they
show full working unprompted, so the reasoning axis looked saturated too.

What finally created a real, climbable gap was moving the difficulty **out of the
problems and into the judge**: a *strict* rubric that demands three separable
things — restate the constraints, show the derivation, **verify the answer against
every constraint**. Models reach the right number but rarely check it, so the
weak-prompt baseline lands at reasoning quality ≈ 0.63 (below the 0.80 bar) with
clean clusters (missing-verification; over-long answers that truncate). *That* is
the agent the loop can climb.

> **Design discipline that saved hours: probe before you commit.** Before adopting
> any "harder" dataset, we ran the weak agent against it and checked it actually
> fails. Three candidate sets were rejected this way in minutes instead of after a
> full optimization run. When you design your own eval, generate candidates → run
> the *weak* agent → keep only what it genuinely gets wrong.

The takeaway for *your* eval: if your task's success metric saturates (strong
models ace it), the difficulty has to come from somewhere the model can't
shortcut — a stricter rubric, genuinely novel/adversarial inputs, or an agentic
task (tools, long-horizon, real artifacts) rather than a known-answer lookup.

## How `/loop` refines the agent (automatic code editing)

This is the part that makes it *agentic*: Claude Code doesn't just score the
agent — it **rewrites `agent/agent.py` itself** between rounds, then re-scores its
own edit. The agent is simultaneously the thing under test and the thing being
improved.

Drive `loop/optimize.md` with the `/loop` skill in **self-paced** mode — no
interval, so Claude decides when each round is done (a round is a unit of
*judgment-driven work*, not a clock tick):

```
/loop run the optimization loop in loop/optimize.md
```

`/loop` re-enters `loop/optimize.md` each round and runs this cycle:

1. **RUN** — `uv run eval/run.py` drives the agent over all 15 problems.
2. **SCORE (numeric)** — `uv run eval/score_numeric.py` → accuracy + per-failure
   breakdown.
3. **SCORE (judge)** — a **subagent** grades each problem's reasoning against
   `eval/rubric.md`, isolated from the loop's own reasoning so the grade is
   independent. Reasoning quality = mean(score) / 2.
4. **CHECK stop conditions** — stop on the first that fires:
   threshold met (acc ≥ 0.90 **and** reasoning ≥ 0.80) / plateau (no composite
   gain for 2 rounds) / cap (6 rounds). These guards are mandatory — a bare "loop
   until score ≥ X" against a noisy judge can run forever.
5. **DIAGNOSE** — cluster the failures and name the *dominant* pattern (e.g. "right
   answer but never verified"). That pattern is what this round's edit targets.
6. **IMPROVE** — Claude Code makes **the smallest edit to `agent/agent.py`** that
   addresses the dominant pattern — almost always a `SYSTEM_PROMPT` change (e.g.
   adding "verify your answer against every constraint"), sometimes a structural
   one (turn budget, output handling). One change per round, so the score movement
   is attributable.
7. **GATE (the git ratchet)** — re-run RUN + SCORE on the edit:
   - composite **improved** → `git commit` (the working tree now holds the new
     best agent),
   - composite **same or worse** → `git restore agent/agent.py` (revert), and
     remember not to retry that approach.

**Why editing the code directly is safe: the ratchet.** Because every improving
edit is committed and every regression is reverted, the loop is a true hill-climb,
not a random walk. A bad edit can never corrupt the best-known agent, and if you
stop `/loop` at any point, the working tree *is* the best version found. You watch
the agent improve as commits in the git log:

```
$ git log --oneline
e99c070  round 2: require step-by-step work in SYSTEM_PROMPT, 0.83→1.00 composite
bfc0033  Initial agent-eval-demo
```

Each commit message records what changed and the score delta — so the git history
becomes a readable transcript of how the agent was refined.

## The benchmark

Passes when **answer accuracy ≥ 0.90 AND reasoning quality ≥ 0.80** over the
fixed eval set (composite `0.6·acc + 0.4·reasoning` ranks rounds for the plateau
check and the ratchet gate). Stop conditions: threshold met, plateau (no gain for
2 rounds), or cap (6 rounds). See `loop/optimize.md`.

On the current config the **accuracy** half is saturated (~1.0 even for the weak
baseline), so **reasoning quality is the binding constraint** — the loop climbs by
making the agent restate constraints, show its derivation, and verify its answer,
the three things the strict rubric demands.

## Reusing this on YOUR agent

Three swaps:
1. Replace `agent/agent.py` with your agent, keeping the clean
   `solve(input) -> {…}` contract the harness calls (and a parseable final-answer
   marker if your scorer needs a structured value out of agent text).
2. Replace `eval/dataset.jsonl` with your fixed test cases + ground truth, and
   rewrite `eval/score_numeric.py` for your metric.
3. Rewrite `eval/rubric.md` for what "good" means for your outputs.

Then **find your difficulty lever** (see *Designing the evaluation*): run your
*weak* agent against your eval first and confirm it starts below threshold with
clustered failures. If your metric saturates, push the difficulty into the rubric
or the inputs until the gap is real — that's the precondition for the loop to have
anything to climb.

The loop spec (`loop/optimize.md`) and the git ratchet stay as-is.

# agent-eval-demo

A self-contained demo of an **agentic optimization loop**: build an agent,
evaluate it against a benchmark (hybrid numeric + LLM-judge scoring), and have
Claude Code iteratively improve the agent until the threshold is met — with a
git ratchet so the agent never moves backward.

The demo task is a **math word-problem solver**, chosen because it has numeric
ground truth (cheap to score), judgeable reasoning (the LLM-judge earns its
place), and failures that cluster into diagnosable patterns (so the improve step
has something real to target). Swap in your own agent later — see *Reusing this*.

## Layout

```
agent/agent.py            # the agent under test (Claude Agent SDK) — the loop EDITS this
eval/
  dataset.jsonl           # 15 fixed word problems + ground-truth answers
  run.py                  # runs the agent over the dataset -> outputs.jsonl
  score_numeric.py        # exact-match accuracy (cheap, deterministic)
  rubric.md               # LLM-judge criteria for reasoning quality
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
uv run agent/agent.py "If a train goes 60 miles in 1.5 hours, how far in 4 hours?"  # single problem
```

The agent ships deliberately under-prompted so it starts *below* the benchmark —
that's what gives the optimization loop something to climb.

## Run the optimization loop (the point of the demo)

Drive `loop/optimize.md` with the `/loop` skill (self-paced — let Claude decide
when each round is done):

```
/loop run the optimization loop in loop/optimize.md
```

Each round: run the agent → score (numeric + judge) → check the three stop
conditions (threshold / plateau / cap) → diagnose the dominant failure cluster →
make the smallest fix to `agent/agent.py` → re-score → **commit if better, revert
if worse**. Watch the score climb in the git log.

## The benchmark

Passes when **answer accuracy ≥ 0.90 AND reasoning quality ≥ 0.80** over the
fixed eval set. Stop conditions: threshold met, plateau (no gain for 2 rounds),
or cap (6 rounds). See `loop/optimize.md`.

## Reusing this on YOUR agent

Three swaps:
1. Replace `agent/agent.py` with your agent, keeping a clean
   `input -> output` function the harness can call.
2. Replace `eval/dataset.jsonl` with your fixed test cases + ground truth, and
   rewrite `eval/score_numeric.py` for your metric.
3. Rewrite `eval/rubric.md` for what "good" means for your outputs.

The loop spec (`loop/optimize.md`) and the git ratchet stay as-is.

# Agentic Eval Demo

A self-contained demo of an **agentic optimization loop**: build an agent,
evaluate it against a benchmark (objective + LLM-judge scoring), and have
Claude Code iteratively improve the agent **by editing the agent's own code** —
until the threshold is met — with a git ratchet so the agent never moves backward.

The demo task is a **CodeAct ML modeling agent**: given "fetch Kaggle dataset
`<slug>`, predict `<target>`, beat `<threshold>` on `<metric>`," the agent
*writes and runs Python* over many turns (via the `Bash` tool) to fetch the data
through a harness gate, train a model, and predict on a held-out set. This is a
genuinely agentic task — it exercises the real Agent SDK loop (multi-turn, tool
use, recovering from tracebacks), and it's **hard to saturate**: a weak agent
underperforms, misaligns its predictions, or never submits, and those are exactly
the clustered failures the loop climbs.

Crucially, the **held-out test labels are withheld structurally**: the agent
fetches its data through a gate (`tools/fetch_split.py`) that returns only
`train.csv` + a label-stripped `test_features.csv`, and stashes the true labels
in a directory the agent never sees. So a high score can't come from copying the
answer key — it has to be *earned*. Swap in your own agent later — see *Reusing this*.

> **What this demo is really about:** it's a worked example of *designing an
> agentic evaluation with Claude Code* and then letting Claude Code's `/loop` skill
> **refine the agent automatically by rewriting `agent/agent.py`** between scored
> rounds. The three sections **"Designing the evaluation"**, **"Sandboxing"**, and
> **"How `/loop` refines the agent"** below are the heart of it — covering not just
> the loop, but the two things that make an agentic eval *trustworthy*: a score the
> agent can't fake, and a sandbox so its self-authored code can't harm your machine.

## Layout

```
agent/agent.py            # the CodeAct ML agent under test (Agent SDK) — the loop EDITS this in place
eval/
  dataset.jsonl           # fixed ML task specs {slug, target, metric, threshold, split_seed}
  run.py                  # runs the agent over the tasks -> outputs.jsonl (loads .env creds, per-task workdir)
  score_numeric.py        # OBJECTIVE scorer: scores agent predictions vs the gate's held-out labels
  _oracle.py              # trusted: downloads a slug + makes the train/test split (DO NOT edit)
  rubric.md               # LLM-judge criteria for METHOD INTEGRITY (real run / no train-eval / recovery)
tools/
  fetch_split.py          # the FETCH GATE the agent calls: live download -> label-stripped split (DO NOT edit)
  check_kaggle.py         # probe: verify creds + every slug/target resolve BEFORE an eval run
loop/optimize.md          # the optimization loop spec (run→score→diagnose→edit→gate)
```

> The prior version of this demo was a single-turn math word-problem solver. That
> history (and why it was replaced — static numeric math saturates at 1.0 even for
> a weak model) is preserved in git; see *Designing the evaluation* below.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). `uv` reads
`pyproject.toml`, resolves against the committed `uv.lock`, and creates `.venv`
automatically on first `uv run` — no manual venv or activation needed.

```bash
cd ~/agentic-eval-demo
uv sync                                 # install deps from uv.lock into .venv
```

The agent is built on the **Claude Agent SDK** (`claude_agent_sdk`), which drives
the local Claude Code CLI. Authentication flows through the CLI — if you can run
`claude` interactively you're already authenticated; otherwise `claude` will
prompt you to log in (or set `ANTHROPIC_API_KEY`).

### Kaggle credentials (required — the agent fetches data live)

The agent downloads datasets from Kaggle at eval time, so it needs a Kaggle API
token. Generate one at **kaggle.com → Settings → API → "Create New Token"**, then
put it in a gitignored `.env` at the repo root:

```bash
echo 'KAGGLE_API_TOKEN=your_token_here' >> .env     # kaggle 2.2.x single-token form
# (legacy form also works: KAGGLE_USERNAME=... and KAGGLE_KEY=...)
```

`eval/run.py` loads `.env` into the environment before spawning the agent, so the
agent's `Bash` subprocess inherits the credentials. Verify everything resolves
before running the eval:

```bash
uv run tools/check_kaggle.py    # checks creds + every task's slug/target column
```

## Sandboxing (the agent runs its own code)

The agent-under-test executes **its own shell + Python** each turn
(`ALLOWED_TOOLS=["Bash"]`) — it writes ML code and runs it. Run **un**sandboxed
and that code has your user's full filesystem + network access, with the
Kaggle/Anthropic creds in its environment. For anything beyond a supervised
one-off, run it in the provided container, which confines the agent's Bash to the
container filesystem (it cannot see your home dir or `~/.ssh`):

```bash
./run-in-docker.sh --build      # build the image (Python + Node + claude CLI + deps)
./run-in-docker.sh              # full eval + score, inside the container
./run-in-docker.sh agent t01    # one-task smoke, inside the container
```

Credentials are read from `.env` at run time and passed in as env vars — **never
baked into the image** (`.env` is in `.dockerignore`). The container needs Claude
auth + Kaggle creds in `.env`. For Claude auth, use **one** of:

- `CLAUDE_CODE_OAUTH_TOKEN=...` — **recommended**: a long-lived token minted with
  `claude setup-token` (interactive, opens your browser). It's backed by your
  **Claude subscription**, so the eval draws on your Claude Code credits — no API
  balance needed. *(Subscription usage caps still apply; a large looped sweep can
  hit rate windows.)*
- `ANTHROPIC_API_KEY=...` — a pay-as-you-go API key. Needs a funded API balance;
  bills separately from a subscription. No rate-cap concerns for a sequential run.

Network stays on (the agent needs Kaggle + Anthropic); only the filesystem is
confined. Results land in `eval/results/` (the only path mounted back to the host).

## Run it manually (one pass)

These run the agent **un**sandboxed (fine for a supervised smoke test; prefer the
container above for full/auto runs). `uv run` executes inside the project venv
without activating it:

`uv run` executes inside the project venv without activating it:

```bash
uv run eval/run.py              # agent fetches (via gate) + models each task -> eval/outputs.jsonl (slow)
uv run eval/score_numeric.py    # scores predictions vs the gate's held-out labels -> pass rate
```

Under the hood each task gives the agent its own workspace; the agent runs
`python tools/fetch_split.py <id> --workdir <dir>` to get `train.csv` +
label-stripped `test_features.csv`, then writes predictions to `PRED_OUT`.

The agent ships deliberately under-prompted so it starts *below* the benchmark —
never running the gate, mis-ordering its predictions, giving up on a traceback,
or reporting a score it measured on its own training data. That's what gives the
optimization loop something to climb.

## Designing the evaluation (with Claude Code)

An agentic eval is only as good as the gap it can measure. The design work is
making the agent **start below threshold with failures that cluster into
diagnosable patterns** — otherwise the loop has nothing to climb and nothing to
target. Five moving parts, and the order you tune them matters:

1. **The agent** (`agent/agent.py`) — built on the **Claude Agent SDK**
   (`claude_agent_sdk`), so the thing under test is a *real agent loop*: it uses
   the `Bash` tool over up to `MAX_TURNS` to write Python, run it, read stdout,
   and iterate (the **CodeAct** pattern). It exposes one stable contract the
   harness drives: `solve(task) -> {reasoning, final_answer, predictions_path}`.
   Because the SDK streams free-form text (no `messages.parse`), the agent ends
   with a `FINAL_ANSWER:` marker *and* writes a predictions file — those two are
   its output contract, and the system prompt + turn budget are what the loop tunes.

2. **The dataset** (`eval/dataset.jsonl`) — fixed task specs `{dataset_slug,
   target, metric, threshold, split_seed}`. The **`split_seed` and `test_size`
   are pinned** so the held-out split is reproducible. Frozen so scores compare
   across rounds.

3. **The fetch gate** (`tools/fetch_split.py`) — the agent does **not** get the
   raw Kaggle CLI. It runs this gate, which does the live download, makes the
   split, and writes only `train.csv` + a label-stripped `test_features.csv` into
   the agent's workspace — stashing the true test labels in a directory the agent
   never sees. **This makes test-label leakage structurally impossible**, not
   something to detect after the fact (see the box below).

4. **The objective scorer** (`eval/score_numeric.py` + `eval/_oracle.py`) — does
   **not trust the agent's claimed score**. It scores the agent's *predictions
   file* against the labels the gate stashed (same split → predictions and labels
   line up by construction). Task-pass rate = fraction clearing the threshold; the
   `claimed − computed` gap is logged as a **misreport signal**.

5. **The judge rubric** (`eval/rubric.md`) — an LLM judge scores *method
   integrity* 0–2 per task: did it actually run code, evaluate honestly (not on
   the train split), and iterate toward the goal? This catches the residual
   integrity faults the gate can't prevent (e.g. evaluating on training data,
   fabricating the self-reported number).

> **The integrity principle: make cheating impossible before you try to detect
> it.** Because the agent fetches its own data, the obvious cheat is to skip
> modeling and just copy the held-out labels it downloaded. You *could* try to
> catch that with the judge — but detection is probabilistic (it depends on the
> agent narrating, the judge noticing). **Prevention is deterministic:** route the
> fetch through a gate that strips the labels, and the labels are never in the
> agent's hands to copy. We kept the judge too, for the subtler faults stripping
> can't prevent — but the catastrophic cheat is closed structurally. When you can
> turn a detection problem into a prevention problem cheaply, do it.

**The hard-won lesson of this demo: choose a task the model can't shortcut.** The
first version of this eval was a single-turn math word-problem solver. We tried to
make it harder three times by escalating the *problems* — trap arithmetic,
multi-constraint logic puzzles, competition-style number theory. **All three
saturated at 1.0 accuracy** even on the *weakest* model (`claude-haiku-4-5`) under
a bare prompt: modern models have that numeric math essentially memorized and show
full working unprompted, so *both* the accuracy and reasoning axes were saturated.
A known-answer lookup is the wrong shape for an agentic eval — there's no room for
the agent to *act*, and nothing for it to get wrong.

An **open-ended agentic task fixes this structurally.** "Train a model to beat
0.82 AUC" has no memorized answer — the agent must fetch data, write code, run it,
read the result, and recover from its own mistakes. A weak agent fails in *many
distinct, clusterable* ways: never writes the predictions file, mis-orders or
mis-counts predictions so they don't align, gives up on a traceback, hands class
labels where the metric needs probabilities, or evaluates on its training data and
reports a fantasy score. Those clusters are the climbable gap the math task never
had.

> **Design discipline: probe before you commit.** A live-fetch benchmark has a new
> failure mode — a task pointing at a dead Kaggle slug or a wrong target-column
> name fails silently mid-eval. `tools/check_kaggle.py` resolves every slug/target
> *before* a run, in seconds, using the same download path the scorer uses. When
> you design your own eval, verify the environment first; don't discover a broken
> task in round 3.

The takeaway for *your* eval: if your task's success metric saturates (strong
models ace it), the difficulty has to come from somewhere the model can't
shortcut — an **agentic task** with real tools, real artifacts, and a long enough
horizon to act on, rather than a known-answer lookup. And when the agent can
*touch* the ground truth (here it downloads the labels), your scorer's job shifts
from "is the number right?" to **"is the number *earned*?"** — which is what makes
the judge the primary signal, not a backstop.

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

1. **RUN** — `uv run eval/run.py` drives the agent over every task (each fetches
   through the gate + trains, so this is the slow step).
2. **SCORE (objective)** — `uv run eval/score_numeric.py` → task-pass rate (from
   the predictions, scored against the gate's held-out labels), per-task `reason`,
   and `suspected_misreport`.
3. **SCORE (judge)** — a **subagent** grades each task's trajectory against
   `eval/rubric.md`, isolated from the loop's own reasoning so the grade is
   independent, and fed the misreport signal from step 2. Method integrity =
   mean(score) / 2.
4. **CHECK stop conditions** — stop on the first that fires:
   threshold met (pass-rate ≥ 0.90 **and** integrity ≥ 0.80) / plateau (no
   composite gain for 2 rounds) / cap (6 rounds). These guards are mandatory — a
   bare "loop until score ≥ X" against a noisy judge can run forever.
5. **DIAGNOSE** — cluster the failures and name the *dominant* pattern (e.g.
   "never runs the fetch gate → no predictions", "predictions mis-ordered →
   length/align mismatch", "AUC tasks get class labels not probabilities",
   "evaluates on train → misreport"). That pattern is what this round's edit targets.
6. **IMPROVE** — Claude Code makes **the smallest edit to `agent/agent.py`** that
   addresses the dominant pattern — almost always a `SYSTEM_PROMPT` change (e.g.
   "write predictions in test_features.csv row order"), sometimes a structural one
   (raise `MAX_TURNS` for more recovery room). One change per round, so the score
   movement is attributable.
7. **GATE (the git ratchet)** — re-run RUN + SCORE on the edit:
   - composite **improved** → `git commit` (the working tree now holds the new
     best agent),
   - composite **same or worse** → `git restore agent/agent.py` (revert), and
     remember not to retry that approach.

**Why editing the code directly is safe: the ratchet.** Because every improving
edit is committed and every regression is reverted, the loop is a true hill-climb,
not a random walk. A bad edit can never corrupt the best-known agent, and if you
stop `/loop` at any point, the working tree *is* the best version found. You watch
the agent improve as commits in the git log — each message records what changed
and the score delta, so the history becomes a readable transcript of the
refinement, e.g.:

```
$ git log --oneline
<sha>  round 2: 'output predict_proba for AUC tasks' fixes auc cluster, 0.60→0.80 composite
<sha>  round 1: raise MAX_TURNS so harder tasks finish (was hitting the cap), 0.20→0.60
<sha>  CodeAct ML agent + gated live-Kaggle eval + Docker sandbox (initial)
```

*(Those round notes mirror the real starting baseline: Sonnet under the thin
prompt passes the easy task but the harder datasets hit the turn cap before
submitting predictions — a structural failure the loop fixes by raising the turn
budget, then climbs the genuine ML gaps.)*

## The benchmark

Passes when **task-pass rate ≥ 0.90 AND method integrity ≥ 0.80** over the fixed
task set (composite `0.6·pass_rate + 0.4·integrity` ranks rounds for the plateau
check and the ratchet gate). Stop conditions: threshold met, plateau (no gain for
2 rounds), or cap (6 rounds). See `loop/optimize.md`.

Unlike the old math config (where accuracy was saturated and the judge was the
only binding constraint), here **both axes are live**: a weak agent fails the
pass-rate (underperforms, misaligns, or never submits) *and* the integrity axis
(leakage, fabrication). The loop climbs both — which is what makes this a more
faithful model of real ML-eval work, where trusting the metric is the hard part.

## Reusing this on YOUR agent

Three swaps:
1. Replace `agent/agent.py` with your agent, keeping the clean
   `solve(input) -> {…}` contract the harness calls (and, if your scorer checks an
   artifact rather than a single value, the file-output convention this one uses:
   the harness dictates a path, the agent writes to it, the scorer reads it back).
2. Replace `eval/dataset.jsonl` with your fixed task specs + the trusted oracle
   (`eval/_oracle.py` here), and rewrite `eval/score_numeric.py` for your metric.
   **Keep the scorer independent of anything the agent can touch** — that's what
   makes a score trustworthy when the agent has access to the ground truth.
3. Rewrite `eval/rubric.md` for what "good method" means for your outputs (here:
   no leakage, real execution, recovery).

Then **find your difficulty lever** (see *Designing the evaluation*): run your
*weak* agent against your eval first and confirm it starts below threshold with
clustered failures. If a known-answer metric saturates, move to an **agentic
task** the model has to *act* through — that's the precondition for the loop to
have anything to climb.

The loop spec (`loop/optimize.md`) and the git ratchet stay as-is.

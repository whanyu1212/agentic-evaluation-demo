# Agentic Eval Demo

A self-contained demo of an **agentic optimization loop**: build an agent, score
it against a benchmark (objective + LLM-judge), and have Claude Code's `/loop`
**improve the agent by editing its own code** between scored rounds — with a git
ratchet so it never moves backward.

The agent under test is a **CodeAct ML modeler**: given *"fetch Kaggle dataset
`<slug>`, predict `<target>`, beat `<threshold>` on `<metric>`,"* it writes and
runs Python over many turns (via the `Bash` tool) to fetch data, train a model,
and predict on a held-out set. Two properties make the eval trustworthy:

- **The score can't be faked.** The agent fetches data through a gate
  (`tools/fetch_split.py`) that returns only `train.csv` + a label-stripped
  `test_features.csv`, stashing the true labels where the agent never sees them.
  A high score has to be *earned* — copying the answer key is structurally
  impossible, not merely judged after the fact.
- **The agent's own code is sandboxed.** It executes shell + Python each turn, so
  it runs in a container that can't touch your filesystem (see [Sandbox](#sandbox)).

## Quickstart

```bash
cd ~/agentic-eval-demo
uv sync                                          # install deps into .venv from uv.lock
echo 'KAGGLE_API_TOKEN=your_token_here' >> .env  # kaggle.com → Settings → API → Create New Token
uv run tools/check_kaggle.py                     # probe: creds + every slug/target resolve

./run-in-docker.sh --build                       # build the sandbox image (once)
./run-in-docker.sh                               # full eval + score, inside the container
```

Results land in `eval/results/` (`outputs.jsonl` + `score.json`) — the only path
mounted back to the host. To drive the optimization loop:

```
/loop run the optimization loop in loop/optimize.md
```

**Dependencies** use [uv](https://docs.astral.sh/uv/): it reads `pyproject.toml`,
resolves against the committed `uv.lock`, and creates `.venv` on first `uv run` —
no manual venv or activation.

**Kaggle creds** are required (the agent downloads datasets live). Put a token in
a gitignored `.env`; `eval/run.py` loads it before spawning the agent, so the
agent's `Bash` subprocess inherits it. The legacy `KAGGLE_USERNAME` + `KAGGLE_KEY`
form also works. `check_kaggle.py` resolves every slug/target *before* a run, so a
dead slug or wrong column name fails in seconds — not in round 3 of a sweep.

## Sandbox

The agent-under-test runs **its own shell + Python** each turn
(`ALLOWED_TOOLS=["Bash"]`). Unsandboxed, that code has your user's full filesystem
+ network access, with your creds in its environment. The container confines its
Bash to the container filesystem (it can't see your home dir or `~/.ssh`); network
stays on, since the agent needs Kaggle + Anthropic.

```bash
./run-in-docker.sh --build      # build the image (Python + Node + claude CLI + deps)
./run-in-docker.sh              # full eval + score, in-container
./run-in-docker.sh agent t01    # one-task smoke, in-container
```

Creds are read from `.env` at run time and passed as env vars — **never baked into
the image** (`.env` is in `.dockerignore`). For Claude auth, use **one** of:

- `CLAUDE_CODE_OAUTH_TOKEN` — *recommended.* A long-lived token from `claude
  setup-token`, backed by your Claude subscription (draws on Claude Code credits,
  no API balance needed). Subscription rate windows still apply to large sweeps.
- `ANTHROPIC_API_KEY` — a pay-as-you-go API key; needs a funded balance, bills
  separately, no rate-cap concerns for a sequential run.

> **Running unsandboxed:** `uv run eval/run.py && uv run eval/score_numeric.py`
> runs the same pass on the host. Fine for a *supervised* one-off; prefer the
> container for full or automated runs.

## How it works

```
┌─ agent/agent.py ─────────────┐      ┌─ harness (trusted, do-not-edit) ─────────┐
│ CodeAct loop (Agent SDK):    │      │ tools/fetch_split.py — gate:             │
│   think → write .py → run    │ ───▶ │   live download → label-stripped split   │
│   → read stdout → iterate    │      │   true labels stashed out of reach       │
│ solve(task) →                │      │ eval/score_numeric.py — preds vs labels  │
│   {reasoning, answer, preds} │      │ eval/rubric.md — judge: method integrity │
└──────────────────────────────┘      └──────────────────────────────────────────┘
              ▲                                          │
              │ /loop edits this file                    │ objective pass-rate
              │                                          ▼ + judge score
              └──────── git ratchet ◀─── DIAGNOSE ◀──────┘
                 (commit if better, revert if worse)
```

Each task: the agent runs `python tools/fetch_split.py <id> --workdir <dir>` to
get its split, trains, writes predictions to `$PRED_OUT`, and ends with a
`FINAL_ANSWER:` marker (its *claimed* score, untrusted). The harness scores the
predictions file against the stashed labels — so the claimed/computed gap is a
built-in misreport signal.

The agent ships deliberately **under-prompted**, so it starts *below* threshold
with diagnosable failures (never runs the gate, mis-orders predictions, gives up
on a traceback, reports a score measured on its own training data). That gap is
what the loop climbs.

### Layout

```
agent/agent.py            # the CodeAct ML agent under test — /loop EDITS this in place
agent/trace.py            # per-step structured trace (crash-safe) for diagnosis
eval/
  dataset.jsonl           # fixed task specs {slug, target, metric, threshold, split_seed}
  run.py                  # runs the agent over the tasks → outputs.jsonl
  score_numeric.py        # OBJECTIVE scorer: predictions vs the gate's held-out labels
  _oracle.py              # trusted: download + train/test split (DO NOT edit)
  rubric.md               # LLM-judge criteria for METHOD INTEGRITY (DO NOT edit)
tools/
  fetch_split.py          # the FETCH GATE: live download → label-stripped split (DO NOT edit)
  check_kaggle.py         # probe: verify creds + every slug/target resolve
  show_trace.py           # read-only trace viewer: per-task timeline + diagnosis
loop/optimize.md          # the optimization-loop spec (run → score → diagnose → edit → gate)
```

## The optimization loop

`/loop` re-enters `loop/optimize.md` each round and runs:

1. **RUN** — `eval/run.py` drives the agent over every task (slow: each fetches +
   trains).
2. **SCORE (objective)** — `eval/score_numeric.py` → task-pass rate, per-task
   `reason`, and `suspected_misreport`.
3. **SCORE (judge)** — a subagent grades each trajectory against `eval/rubric.md`,
   isolated from the loop's reasoning. Method integrity = mean(score) / 2.
4. **CHECK** — stop on the first of: threshold met (pass ≥ 0.90 **and** integrity
   ≥ 0.80) / plateau (no composite gain for 2 rounds) / cap (6 rounds). Mandatory
   guards — a bare "loop until score ≥ X" against a noisy judge runs forever.
5. **DIAGNOSE** — cluster the failures, name the *dominant* one (e.g. "AUC tasks
   get class labels not probabilities", "predictions mis-ordered → length
   mismatch"). That's what this round's edit targets.
6. **IMPROVE** — the *smallest* edit to `agent/agent.py` that addresses it (usually
   a `SYSTEM_PROMPT` change; sometimes structural, e.g. raise `MAX_TURNS`). One
   change per round, so the score movement is attributable.
7. **GATE (the ratchet)** — re-run + re-score. Composite up → `git commit`;
   composite same or worse → `git restore agent/agent.py`.

Composite = `0.6·pass_rate + 0.4·integrity`, used only to rank rounds. **The
ratchet is what makes editing the agent's code safe:** every improvement is
committed and every regression reverted, so it's a true hill-climb — a bad edit
can't corrupt the best-known agent, and whenever you stop, the working tree *is*
the best version. The git log becomes a readable transcript of the refinement:

```
$ git log --oneline
<sha>  round 2: output predict_proba for AUC tasks — fixes auc cluster, 0.60→0.80
<sha>  round 1: raise MAX_TURNS so harder tasks finish before the cap, 0.20→0.60
<sha>  CodeAct ML agent + gated live-Kaggle eval + Docker sandbox (initial)
```

## Why it's built this way

**Make cheating impossible before you try to detect it.** Because the agent
fetches its own data, the obvious cheat is to skip modeling and copy the labels it
downloaded. Detection (via the judge) is probabilistic — it depends on the agent
narrating and the judge noticing. Prevention is deterministic: the gate strips the
labels, so they're never in the agent's hands. The judge stays for the *subtler*
faults stripping can't prevent (evaluating on the train split, fabricating the
self-reported number), but the catastrophic cheat is closed structurally.

**Choose a task the model can't shortcut.** The first version of this eval was a
single-turn math word-problem solver. We tried escalating the *problems* three
times (trap arithmetic → logic puzzles → competition number theory); all three
saturated at 1.0 even on the weakest model, because modern models have that math
memorized. A known-answer lookup is the wrong shape — there's no room for the agent
to *act*. An open-ended agentic task ("beat 0.82 AUC") fixes this structurally: no
memorized answer, and a weak agent fails in many *distinct, clusterable* ways —
exactly the climbable gap the math task never had. (That history is preserved in
git.)

The takeaway: when your success metric saturates, the difficulty has to come from
somewhere the model can't shortcut — an agentic task with real tools and a long
enough horizon. And once the agent can *touch* the ground truth, your scorer's job
shifts from *"is the number right?"* to **"is the number earned?"**

## Reusing this on your agent

1. Replace `agent/agent.py` with your agent, keeping the `solve(input) -> {…}`
   contract — and, if your scorer checks an artifact, the file-output convention
   (harness dictates a path, agent writes it, scorer reads it back).
2. Replace `eval/dataset.jsonl` + the oracle, and rewrite `eval/score_numeric.py`
   for your metric. **Keep the scorer independent of anything the agent can touch**
   — that's what makes a score trustworthy when the agent has the ground truth.
3. Rewrite `eval/rubric.md` for what "good method" means for your outputs.

Then **find your difficulty lever**: run your *weak* agent first and confirm it
starts below threshold with clustered failures. If a known-answer metric
saturates, move to an agentic task the model must *act* through. The loop spec
(`loop/optimize.md`) and the git ratchet stay as-is.

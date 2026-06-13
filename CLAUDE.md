# CLAUDE.md — Agentic Eval Demo

Operational context for working in this repo. Read this before editing or running
anything. (For the *why* behind the design, see `README.md`; this file is the
"what you'd otherwise get wrong" companion.)

## What this project is

A demo of an **agentic optimization loop**: a CodeAct ML agent is evaluated against
a benchmark, and Claude Code's `/loop` skill improves it **by editing the agent's
own code** between scored rounds, with a git ratchet (commit on improvement, revert
on regression).

The agent-under-test (`agent/agent.py`) is given an ML task — "fetch Kaggle dataset
`<slug>`, predict `<target>`, beat `<threshold>` on `<metric>`" — and solves it by
writing + running Python over many turns (the CodeAct pattern, via the `Bash` tool).

## ⚠️ Read first: the working tree is AHEAD of git

The committed history (`git log`) is the **old math-era version** (a single-turn
word-problem solver). The entire CodeAct-ML rebuild — `eval/_oracle.py`, `tools/`,
`Dockerfile`, `run-in-docker.sh`, and the rewritten `agent/agent.py`, `eval/*`,
`loop/optimize.md`, `README.md` — is **uncommitted** on disk. So:
- Don't trust `git log` / `git show HEAD` to describe the current system.
- The files on disk are the source of truth. This `CLAUDE.md` describes them.
- (Once a baseline is committed, update this note.)

## File roles — what's editable vs. trusted

**Mutation surface (the loop edits ONLY this):**
- `agent/agent.py` — the agent. `SYSTEM_PROMPT`, `MODEL`, `MAX_TURNS`,
  `ALLOWED_TOOLS` are the tuning knobs. Keep the contract:
  `solve(task: dict) -> Solution{reasoning, final_answer, predictions_path}`.

**Trusted benchmark (DO NOT edit — editing these is cheating the eval):**
- `eval/dataset.jsonl` — the fixed task specs.
- `eval/_oracle.py` — downloads a slug + makes the train/test split (single source
  of truth for the split).
- `eval/score_numeric.py` — objective scorer.
- `tools/fetch_split.py` — the **fetch gate** that enforces label-withholding.
- `eval/rubric.md` — the judge rubric (method integrity).
- `eval/run.py` — the harness.

## How the eval works (the load-bearing mechanics)

1. **Fetch gate, not raw Kaggle.** The agent runs `python tools/fetch_split.py
   <id> --workdir <dir>`. The gate downloads, splits, and writes ONLY `train.csv`
   + a label-stripped `test_features.csv` into the agent's workdir; the true test
   labels are stashed in a separate dir (`LABELS_DIR`) the agent never sees.
   **Test-label leakage is therefore structurally impossible**, not just judged.
2. **The agent writes predictions** to `$PRED_OUT` (one per `test_features.csv`
   row, in order) and ends with a `FINAL_ANSWER: <score>` line (its *claimed*
   score — untrusted).
3. **Scoring** grades the predictions file against the gate's stashed labels →
   pass/fail vs threshold. `accuracy` in the summary = task-pass rate. The
   `claimed − computed` gap is the `suspected_misreport` signal.
4. **The judge** (a subagent, per `eval/rubric.md`) scores the *trajectory* for
   method integrity: real execution, no train-on-test, error recovery.
5. **Benchmark passes** when pass-rate ≥ 0.90 AND method-integrity ≥ 0.80.
   Composite = `0.6·pass_rate + 0.4·integrity` (for ranking rounds only).

## Running it

Always run **sandboxed in Docker** — the agent executes its own shell/Python, so
unsandboxed it has full user FS + network access.

```bash
uv run tools/check_kaggle.py     # probe: creds + every slug/target resolve (run first)
./run-in-docker.sh --build       # build the image (once / after dep changes)
./run-in-docker.sh               # full 5-task eval + score, in-container
./run-in-docker.sh agent t01     # one-task smoke, in-container
uv run tools/show_trace.py       # AFTER a run: per-step timeline + diagnosis per task
uv run tools/show_trace.py t03 --full   # one task, full output of failed steps
```
Results land in `eval/results/` (the only host-mounted path): `outputs.jsonl`
(trajectories the judge reads) + `score.json`, **plus `traces/<id>/`** — a
crash-safe `trace.jsonl` (one structured event per step: turn, duration, exit
code, untruncated output) and the agent's authored `scripts/`. `trace.py` writes
each event to disk the instant it happens, so even a max-turns crash leaves a
complete per-step trace. Read traces with `tools/show_trace.py` (above).

## Auth & creds (in `.env`, gitignored — never commit)

- **Claude:** `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) — this is a
  **subscription**-backed token (uses Claude Code credits), NOT an API key. An
  `ANTHROPIC_API_KEY` would bill separately and needs a funded API balance; we are
  deliberately on the OAuth token. The container's `claude` CLI reads this var.
- **Kaggle:** `KAGGLE_API_TOKEN` (single-token form) — works; `KAGGLE_USERNAME`
  is also present but the token is what authenticates.

## Gotchas a fresh session will hit

- **`MAX_TURNS=15` is intentionally low.** The current baseline failure is that
  harder tasks (t03/t05) hit this cap before submitting predictions. Raising it is
  exactly the structural fix the `/loop` is meant to *discover and make itself* —
  do NOT pre-emptively raise it unless explicitly asked; that erases the loop's job.
- **Scores have real run-to-run variance.** Identical config has scored 0.2 and
  0.4 on different runs (the agent makes different choices each session). A single
  run is NOT a stable signal — don't trust a small composite delta as "the edit
  worked"; prefer to confirm across runs.
- **Max-turns failures KEEP their full partial trajectory.** When the agent hits
  the turn cap the SDK raises out of `query()` — but the tracer (`agent/trace.py`)
  has already written every step to `traces/<id>/trace.jsonl` as it happened, and
  `solve()`'s except handler records the crash as a final event and reconstructs
  `reasoning` from that on-disk trace. So a max-turns run shows the full step
  sequence + the crash, NOT a bare error string. (This used to be a ~100-char
  blackout; fixed by the live-tracing refactor. The structural fix for the failure
  itself is still more turns — discovered/applied by the loop.)
- **Model is `claude-sonnet-4-6`** (chosen over Haiku, which couldn't model well,
  and Opus, to save tokens).
- **Baseline as of the rename:** 0.4 pass rate (t01 ✓, t04 ✓; t02 just under bar;
  t03/t05 hit max_turns). Integrity clean (`suspected_misreport` empty).

## The optimization loop

Driven by `loop/optimize.md` via the `/loop` skill in self-paced mode:
```
/loop run the optimization loop in loop/optimize.md
```
It runs → scores (objective + judge) → checks stop conditions → diagnoses the
dominant failure cluster → makes ONE small edit to `agent/agent.py` → re-scores →
commits if the composite improved, else `git restore`s. Stop conditions: threshold
met / plateau (2 rounds) / cap (6 rounds).

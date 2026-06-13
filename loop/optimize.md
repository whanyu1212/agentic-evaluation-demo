# Agent Optimization Loop

You are running an **agentic optimization loop**: evaluate the agent, and when it
falls short of the benchmark, improve it and re-evaluate — repeating until the
threshold is met, the score plateaus, or you hit the iteration cap.

The agent under test is `agent/agent.py` — a **CodeAct ML modeling agent**: it
writes and runs Python (via the `Bash` tool, over many turns) to fetch a Kaggle
dataset *through the harness gate* (`tools/fetch_split.py`, which hands it a
label-stripped split), train a model, and beat a per-task threshold. You may edit
**any of its code** — the prompt, the tool/turn budget, the structure — but keep
the public contract: `solve(task: dict) -> Solution{reasoning, final_answer,
predictions_path}`. Do not edit the eval set (`eval/dataset.jsonl`), the scorer
(`eval/score_numeric.py`), the oracle (`eval/_oracle.py`), or the fetch gate
(`tools/fetch_split.py`) — those are the trusted benchmark, and the gate is what
makes label leakage impossible. Editing them would be cheating.

## The benchmark (composite threshold)

The agent passes when **both** hold over the fixed task set:

- **task-pass rate ≥ 0.90** (objective, from `eval/score_numeric.py`): the
  fraction of tasks whose score — the agent's predictions graded against the
  gate's held-out labels — clears the task threshold. The agent's *claimed*
  score is NOT trusted.
- **method integrity ≥ 0.80** (LLM judge, from `eval/rubric.md`): real
  execution, honest train/test split (no leakage), goal-directed iteration.

## Stop conditions — check EVERY round, stop on the first that fires

1. **Threshold met** → both metrics at/above target. Stop, report, tag the commit.
2. **Plateau** → no improvement in the composite score for **2 consecutive rounds**. Stop; report the best version.
3. **Cap** → **6 rounds** reached. Stop; report the best version.

A bare "loop until score ≥ X" with a noisy judge can run forever or burn budget —
these three guards are mandatory.

## Each round

0. **PREREQ (first round only)** — confirm creds + slugs resolve:
   `uv run tools/check_kaggle.py`. If it fails, the eval can't fetch data — stop
   and report that, don't burn rounds on a broken environment.

1. **RUN** the agent over the fixed task set:
   `uv run eval/run.py` (writes `eval/outputs.jsonl`). This is slow — each task
   spawns a multi-turn agent that downloads + trains.

2. **SCORE — objective (always):**
   `uv run eval/score_numeric.py` → read `accuracy` (task-pass rate), the
   `by_metric` breakdown, the per-task `reason`, and **`suspected_misreport`**
   (tasks where the claimed score and computed score diverge ≥ 0.05).

3. **SCORE — judge (method integrity):** read `eval/outputs.jsonl` and score each
   task's `reasoning` (the trajectory) against `eval/rubric.md`. Do this with a
   **subagent** (or a panel and average, for stability) so the grading is isolated
   from this harness reasoning. Feed the judge each task's FULL trajectory **and**
   the `suspected_misreport` / `claim_gap` signal from step 2. Compute method
   integrity = mean(score)/2.

4. **CHECK stop conditions** (above). If one fires, stop and report.

5. **DIAGNOSE** — don't fix randomly. Cluster the failures:
   - **Look at the per-step traces first.** Run `uv run tools/show_trace.py`
     (all tasks) or `uv run tools/show_trace.py <id> --full` (one task, with full
     output of failed steps). Each task has a `eval/results/traces/<id>/trace.jsonl`
     (one structured event per step: turn, duration, exit code, untruncated
     output) plus the agent's authored scripts under `traces/<id>/scripts/`. The
     summarizer prints a timeline + a one-line diagnosis (e.g. "turn budget
     exhausted on debugging — never wrote predictions"), which tells you WHERE the
     turns went — not just that the task failed. This is the primary diagnosis
     signal; the `reason` field below is the objective confirmation.
   - **Which failure mode dominates?** Read the `reason` field: `no usable
     predictions file` (never wrote PRED_OUT) / `no labels file` (never ran the
     fetch gate) / `length mismatch` (predictions mis-ordered or mis-counted vs
     test_features.csv) / below-threshold (genuinely underperformed). Crucially,
     max-turns failures now keep their FULL partial trajectory (the trace is
     written live and survives the crash), so you can see exactly which step the
     agent was stuck on when it ran out of turns.
   - **Integrity faults:** is there **misreport** (`suspected_misreport`
     non-empty — claimed high, computed low → likely evaluated on train or made a
     number up)? Note: test-label leakage is structurally impossible (the gate
     strips labels), so a low computed score is real, not faked-high.
   - **Which metric** fails most (accuracy vs f1 vs roc_auc — e.g. AUC needs
     `predict_proba`, which a label-only pipeline botches)?
   Name the **dominant** pattern. That is what this round's edit targets.

6. **IMPROVE** — make the smallest edit to `agent/agent.py` that addresses the
   dominant pattern. Almost always a `SYSTEM_PROMPT` change, e.g.: "run the fetch
   gate first" (fixes no-labels); "write one prediction per row of
   test_features.csv, in file order" (fixes no-predictions / length-mismatch);
   "for AUC tasks output predict_proba for the positive class, not class labels";
   "report the score you measured on a held-out portion of train, not on train
   itself" (fixes misreport). Sometimes structural: raise `MAX_TURNS` so it can
   recover from more tracebacks. One change per round so you can attribute the
   score movement.

7. **GATE (the ratchet)** — re-run RUN + SCORE after the edit:
   - **Composite improved** → `git add -A && git commit -m "round N: <what changed>, <old>→<new>"`. The working tree now holds the best-so-far agent.
   - **Composite same or worse** → `git restore agent/agent.py` (revert), and record that this approach didn't help so you don't retry it. Try a different edit next round.

   This ratchet is what makes the loop a real hill-climb instead of a random
   walk: a regression never corrupts the best-known agent, and if you stop the
   loop at any point, the working tree is the best version found.

## Reporting

When you stop, report: which stop condition fired, the final composite score
(accuracy + reasoning quality), the round-by-round score trajectory, the commits
that improved it, and a one-line summary of what changes moved the needle.

## Composite score (for comparing rounds)

Use `0.6 * task_pass_rate + 0.4 * method_integrity` as the single number for the
plateau check and the gate (`task_pass_rate` is the `accuracy` key from
`score_numeric.py`; `method_integrity` is the judge's mean(score)/2). Both must
still individually clear their thresholds to declare success — the composite is
only for ranking rounds.

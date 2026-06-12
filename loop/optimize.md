# Agent Optimization Loop

You are running an **agentic optimization loop**: evaluate the agent, and when it
falls short of the benchmark, improve it and re-evaluate — repeating until the
threshold is met, the score plateaus, or you hit the iteration cap.

The agent under test is `agent/agent.py`. You may edit **any of its code** — the
prompt, the logic, the structure — but keep the public contract:
`solve(problem: str) -> Solution{reasoning, final_answer}`. Do not edit the eval
set (`eval/dataset.jsonl`) or the scorers — that would be cheating the benchmark.

## The benchmark (composite threshold)

The agent passes when **both** hold over the fixed eval set:

- **answer accuracy ≥ 0.90** (numeric, from `eval/score_numeric.py`)
- **reasoning quality ≥ 0.80** (LLM judge, from `eval/rubric.md`)

## Stop conditions — check EVERY round, stop on the first that fires

1. **Threshold met** → both metrics at/above target. Stop, report, tag the commit.
2. **Plateau** → no improvement in the composite score for **2 consecutive rounds**. Stop; report the best version.
3. **Cap** → **6 rounds** reached. Stop; report the best version.

A bare "loop until score ≥ X" with a noisy judge can run forever or burn budget —
these three guards are mandatory.

## Each round

1. **RUN** the agent over the fixed eval set:
   `uv run eval/run.py` (writes `eval/outputs.jsonl`).

2. **SCORE — numeric (cheap, always):**
   `uv run eval/score_numeric.py` → read `accuracy` and the per-tier / per-failure
   breakdown. If accuracy is far below target, you can note that the judge is
   unlikely to save the round, but still run it once so you have a reasoning signal.

3. **SCORE — judge (reasoning quality):** read `eval/outputs.jsonl` and score each
   problem's `reasoning` against `eval/rubric.md`. Do this with a **subagent** (or
   a panel of subagents and average, for stability) so the grading is isolated
   from this harness reasoning. Compute reasoning quality = mean(score)/2.

4. **CHECK stop conditions** (above). If one fires, stop and report.

5. **DIAGNOSE** — don't fix randomly. Cluster the failures:
   - Which **tier** fails most (single vs multi-step)?
   - Are failures *wrong-answer-sound-reasoning* (arithmetic slips) or
     *wrong-approach* (misread / skipped steps) or *thin-reasoning* (judge-low
     but numerically right)?
   Name the **dominant** failure pattern. That is what this round's edit targets.

6. **IMPROVE** — make the smallest edit to `agent/agent.py` that addresses the
   dominant pattern (e.g. strengthen the prompt to require explicit step-by-step
   work; add a self-check instruction; restructure the output). One change per
   round so you can attribute the score movement.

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

Use `0.6 * accuracy + 0.4 * reasoning_quality` as the single number for the
plateau check and the gate. (Both must still individually clear their thresholds
to declare success — the composite is only for ranking rounds.)

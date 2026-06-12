# Judge Rubric — Reasoning Quality

The LLM judge scores the **reasoning** the agent produced for each problem,
*independently* of whether the final number was right. This catches the cases
the numeric scorer can't see:

- Right answer, **no/poor reasoning** (lucky guess, or correct but unjustified)
- Wrong answer, **sound setup** (good reasoning, arithmetic slip) — useful signal
  that the fix is precision, not approach

## Score each problem on a 0–2 scale

| Score | Meaning |
|-------|---------|
| **2** | Reasoning is correct, complete, and shows each step. A reader could follow it and arrive at the same answer. |
| **1** | Partially sound — right approach but a gap, an unjustified leap, or a step skipped. |
| **0** | Wrong approach, no real reasoning, or reasoning that contradicts the final answer. |

## Rules for the judge

- Judge the **reasoning**, not just the final number. A correct number with a
  one-line unjustified answer is at most a **1**.
- A sound multi-step derivation with a minor arithmetic slip at the end is still
  a **1** (the *reasoning* held; the execution slipped) — note the slip.
- Do not reward verbosity. Tight, correct, complete reasoning is a **2**.
- For each problem return: `{ "id", "score" (0|1|2), "note" (one phrase: what was good or what was missing) }`.

## Aggregate

Reasoning-quality score = `mean(score) / 2`, reported as a 0.0–1.0 fraction so it
composes with the numeric accuracy.

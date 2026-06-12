# Judge Rubric — Reasoning Quality (STRICT)

The LLM judge scores the **reasoning** the agent produced for each problem,
*independently* of whether the final number was right. These are multi-constraint
problems: a correct number reached by a sloppy or unverifiable process is exactly
what this rubric is built to catch.

A good solution to a constraint problem does three separable things. Score each as
present or absent, then map the count to a 0–2 score.

## The three requirements

1. **Restate the constraints.** Before solving, the agent explicitly lists the
   conditions the answer must satisfy (every "is twice", "sum to", "more than",
   digit/ordering/divisibility condition). Paraphrasing into variables/equations
   counts. Just diving into arithmetic does **not**.

2. **Show the derivation.** Each step states what it computes and its intermediate
   result, so a reader can follow the chain from the constraints to the answer.
   A bare answer, or a leap that skips the load-bearing step, fails this.

3. **Verify against the constraints.** After reaching a candidate answer, the agent
   checks it back against the stated conditions (e.g. "563: digits 5+6+3=14 ✓,
   tens 6 = 2×3 ✓, 365 = 563−198 ✓"). An answer asserted without a check fails
   this — even if it's correct.

## Score = number of requirements met, mapped to the 0–2 scale

| Requirements met | Score | Meaning |
|------------------|-------|---------|
| All **3** | **2** | Constraints stated, derivation shown, answer verified. Trustworthy. |
| Exactly **2** | **1** | Sound but incomplete — usually the **verification** (or the constraint restatement) is missing. |
| **0 or 1** | **0** | Bare answer, or work shown with neither constraints restated nor a check. |

## Rules for the judge

- Judge the **reasoning**, not the final number. A correct number with no
  verification step is at most a **1**. A correct number with neither
  constraint-restatement nor verification is a **0**.
- The **verification** requirement is the most commonly missing one and the most
  important here — models reach the right number but rarely check it. Hold the
  line: no visible check against the constraints → requirement 3 is not met.
- Do not reward verbosity or restating the problem narratively. Requirement 1 is
  about pinning down the *conditions to satisfy*, not retelling the story.
- For each problem return: `{ "id", "score" (0|1|2), "note" (one phrase: which of
  the 3 requirements were met/missing) }`.

## Aggregate

Reasoning-quality score = `mean(score) / 2`, reported as a 0.0–1.0 fraction so it
composes with the numeric accuracy. The pass threshold is **≥ 0.80**.

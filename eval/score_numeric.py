"""Cheap, deterministic scorer: exact-match accuracy on the final number.

This is the numeric half of the hybrid score. It runs every round, needs no
LLM, and fails fast — if accuracy is already below threshold there's no point
paying for the judge. Prints a JSON summary the harness can read.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs.jsonl"

# Word-problem answers are exact; allow a tiny tolerance only for float rounding
# (e.g. the 69.12 tax problem).
ABS_TOL = 1e-2


def is_correct(expected: float, got) -> bool:
    if got is None:
        return False
    try:
        got = float(got)
    except (TypeError, ValueError):
        return False
    if math.isnan(got):
        return False
    return math.isclose(float(expected), got, abs_tol=ABS_TOL)


def main() -> None:
    rows = [json.loads(line) for line in OUTPUTS.open() if line.strip()]
    total = len(rows)
    correct, failures = 0, []
    for r in rows:
        ok = is_correct(r["expected"], r["final_answer"])
        if ok:
            correct += 1
        else:
            failures.append({
                "id": r["id"],
                "tier": r["tier"],
                "problem": r["problem"],
                "expected": r["expected"],
                "got": r["final_answer"],
                "error": r.get("error"),
            })

    accuracy = correct / total if total else 0.0
    # Tier breakdown helps the DIAGNOSE step see WHERE failures cluster.
    by_tier: dict[str, dict[str, int]] = {}
    for r in rows:
        t = by_tier.setdefault(r["tier"], {"correct": 0, "total": 0})
        t["total"] += 1
        if is_correct(r["expected"], r["final_answer"]):
            t["correct"] += 1

    summary = {
        "metric": "answer_accuracy",
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
        "by_tier": by_tier,
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

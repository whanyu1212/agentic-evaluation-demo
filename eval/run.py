"""Run the agent over the FIXED eval set and capture outputs.

Writes eval/outputs.jsonl: one row per problem with the agent's reasoning and
final_answer alongside the ground truth. This file is the input to BOTH scorers
(numeric + judge), so the agent runs once per round, not once per scorer.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Make `agent` importable when run from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.agent import solve  # noqa: E402

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset.jsonl"
OUTPUTS = HERE / "outputs.jsonl"


def load_dataset() -> list[dict]:
    with DATASET.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_one(case: dict) -> dict:
    try:
        sol = solve(case["problem"])
        reasoning, final_answer = sol.reasoning, sol.final_answer
        error = None
    except Exception as e:  # capture, don't crash the whole run on one bad case
        reasoning, final_answer, error = "", None, f"{type(e).__name__}: {e}"
    return {
        "id": case["id"],
        "tier": case["tier"],
        "problem": case["problem"],
        "expected": case["answer"],
        "reasoning": reasoning,
        "final_answer": final_answer,
        "error": error,
    }


def main() -> None:
    dataset = load_dataset()
    # Parallelize across cases — runs are independent. Modest worker count to
    # stay under rate limits.
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run_one, dataset))
    results.sort(key=lambda r: r["id"])
    with OUTPUTS.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Ran {len(results)} cases -> {OUTPUTS}")


if __name__ == "__main__":
    main()

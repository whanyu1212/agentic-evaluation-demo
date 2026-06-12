"""The agent under test: a math word-problem solver.

This is the MUTATION SURFACE. The optimization loop edits this file (prompt,
logic, structure) to push the eval score up. Keep the public contract stable so
the harness can keep driving it:

    solve(problem: str) -> Solution        # {reasoning: str, final_answer: float}

Everything else inside is fair game to rewrite.
"""

from __future__ import annotations

import os
from pydantic import BaseModel

import anthropic

MODEL = "claude-opus-4-8"


class Solution(BaseModel):
    """Structured agent output.

    Splitting reasoning from final_answer is what lets the harness score the
    two halves independently: final_answer feeds the cheap exact-match metric,
    reasoning feeds the LLM judge.
    """

    reasoning: str
    final_answer: float


# --- The agent's prompt. This is the primary thing the optimization loop tunes. ---
SYSTEM_PROMPT = """You are a math word-problem solver.
Read the problem and give your answer."""


def solve(problem: str) -> Solution:
    """Solve one word problem. Returns structured {reasoning, final_answer}."""
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    response = client.messages.parse(
        model=MODEL,
        max_tokens=2000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": problem}],
        output_format=Solution,
    )
    parsed = response.parsed_output
    if parsed is None:
        # Refusal or schema miss — surface a sentinel the scorer treats as wrong.
        return Solution(reasoning="(no structured output returned)", final_answer=float("nan"))
    return parsed


if __name__ == "__main__":
    # Manual smoke test: python agent/agent.py "If a train travels 60 miles in 1.5 hours, what is its speed in mph?"
    import sys

    problem = sys.argv[1] if len(sys.argv) > 1 else "What is 12 times 9?"
    sol = solve(problem)
    print(f"reasoning: {sol.reasoning}")
    print(f"answer:    {sol.final_answer}")

"""The agent under test: a math word-problem solver.

This is the MUTATION SURFACE. The optimization loop edits this file (prompt,
logic, structure) to push the eval score up. Keep the public contract stable so
the harness can keep driving it:

    solve(problem: str) -> Solution        # {reasoning: str, final_answer: float}

Everything else inside is fair game to rewrite.

Built on the **Claude Agent SDK** (`claude_agent_sdk`), which drives the local
Claude Code agent loop rather than making a single stateless Messages API call.
That means a real agent (system prompt + optional tools + multi-turn budget) is
solving each problem. The trade-off the SDK forces on us: there is no
`messages.parse(output_format=...)` to hand us a typed object — the agent streams
free-form text. So the agent's contract with the harness is a *textual* one: the
agent must end its answer with a parseable marker, and `solve()` extracts the
structured {reasoning, final_answer} out of that text. That extraction boundary
is `_parse_solution()` below.
"""

from __future__ import annotations

import asyncio
import re

from pydantic import BaseModel

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    query,
)

MODEL = "claude-opus-4-8"

# Sentinel the scorer treats as wrong (refusal, parse miss, or agent error).
_NO_ANSWER = float("nan")

# The agent is asked to end with this marker so we can recover a numeric answer
# from free-form agent text. Keep this in sync with SYSTEM_PROMPT.
ANSWER_MARKER = "FINAL_ANSWER:"


class Solution(BaseModel):
    """Structured agent output.

    Splitting reasoning from final_answer is what lets the harness score the
    two halves independently: final_answer feeds the cheap exact-match metric,
    reasoning feeds the LLM judge.
    """

    reasoning: str
    final_answer: float


# --- The agent's prompt. This is the primary thing the optimization loop tunes. ---
# Note the contract clause: it MUST end with the ANSWER_MARKER line so _parse_solution
# can recover a number. Without that, every answer parses as NaN (= wrong).
SYSTEM_PROMPT = f"""You are a math word-problem solver.
Solve the problem by showing your work step by step: state what each step computes
and the intermediate result, so a reader can follow the derivation to the answer.
Then end your response with a line of the form `{ANSWER_MARKER} <number>`."""


# Tools the agent is allowed to use without a permission prompt. Empty = pure
# reasoning (no file/bash/web access), which suits self-contained math problems
# and keeps each run cheap and deterministic-ish. The loop may widen this later.
ALLOWED_TOOLS: list[str] = []


def _clean_number(raw: str) -> float:
    """Coerce a captured answer fragment like `$1,200.00 dollars` to a float.

    The scorer only compares numeric value (within 1e-2), so `$1,200.00` and
    `1200` must parse identically — being lenient here recovers a *correctly
    reasoned* answer that's merely formatted with currency/commas/units, rather
    than scoring it wrong on a formatting artifact. Raises ValueError if no
    number is present so the caller can decide the fallback.
    """
    cleaned = raw.replace(",", "").replace("$", "")
    # Grab the first signed decimal (handles trailing units like "mph"/"dollars"
    # and a leading currency symbol already stripped above).
    m = re.search(r"[-+]?\d*\.?\d+", cleaned)
    if not m:
        raise ValueError(f"no number in {raw!r}")
    return float(m.group())


def _parse_solution(agent_text: str) -> Solution:
    """Turn the agent's free-form text into a structured {reasoning, final_answer}.

    This is the new structured-output boundary: the Agent SDK streams text, not a
    typed object, so we recover the number from `agent_text` here. Everything the
    agent wrote is the `reasoning` (the judge scores the whole derivation); the
    number after ANSWER_MARKER is the `final_answer`.

    Policy:
      - Lenient on number *shape* — strip currency/commas/units (see _clean_number).
      - Strict on the *marker* — if the agent never emits ANSWER_MARKER, return
        _NO_ANSWER (counts as wrong) rather than scavenging the last number from
        the prose. A missing marker is a real, diagnosable failure (the agent
        ignored the format contract); letting the optimization loop SEE it — and
        fix it by strengthening the prompt — is the whole point. Lenient
        last-number rescue would mask exactly that signal.
    """
    reasoning = agent_text.strip()
    # Last marker wins, in case the agent restates it; capture the rest of that line.
    matches = re.findall(rf"{re.escape(ANSWER_MARKER)}\s*(.+)", agent_text)
    if not matches:
        return Solution(reasoning=reasoning or "(no answer marker emitted)", final_answer=_NO_ANSWER)
    try:
        final_answer = _clean_number(matches[-1])
    except ValueError:
        final_answer = _NO_ANSWER
    return Solution(reasoning=reasoning, final_answer=final_answer)


async def _run_agent(problem: str) -> str:
    """Drive the Claude Agent SDK over one problem; return the agent's full text.

    We concatenate the text of every TextBlock the agent emits, and fall back to
    ResultMessage.result (the SDK's aggregated final text) if no TextBlocks came
    through. max_turns=1 keeps this a single solve pass.
    """
    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        allowed_tools=ALLOWED_TOOLS,
        model=MODEL,
        max_turns=1,
        # Load NO ambient Claude Code settings (user/project/local). This isolates
        # the agent-under-test from the host session's output style and other
        # config, so eval outputs depend only on SYSTEM_PROMPT — a reproducible,
        # rubric-shaped signal for the judge instead of stray formatting.
        setting_sources=[],
    )

    chunks: list[str] = []
    result_text: str | None = None
    async for message in query(prompt=problem, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    chunks.append(block.text)
        elif isinstance(message, ResultMessage):
            result_text = message.result

    text = "\n".join(chunks).strip()
    return text or (result_text or "")


def solve(problem: str) -> Solution:
    """Solve one word problem. Returns structured {reasoning, final_answer}.

    Sync wrapper over the async Agent SDK so the existing eval harness (which
    calls solve() inside a ThreadPoolExecutor) keeps working unchanged: each
    worker thread gets its own event loop via asyncio.run().
    """
    try:
        agent_text = asyncio.run(_run_agent(problem))
    except Exception as e:  # SDK/CLI failure — surface a wrong-but-non-crashing result
        return Solution(reasoning=f"(agent error: {type(e).__name__}: {e})", final_answer=_NO_ANSWER)

    return _parse_solution(agent_text)


if __name__ == "__main__":
    # Manual smoke test: uv run python agent/agent.py "If a train travels 60 miles in 1.5 hours, what is its speed in mph?"
    import sys

    problem = sys.argv[1] if len(sys.argv) > 1 else "What is 12 times 9?"
    sol = solve(problem)
    print(f"reasoning: {sol.reasoning}")
    print(f"answer:    {sol.final_answer}")

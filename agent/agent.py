"""The agent under test: a **CodeAct ML modeling agent**.

This is the MUTATION SURFACE. The optimization loop edits this file (prompt,
tool budget, structure) to push the eval score up. Keep the public contract
stable so the harness can keep driving it:

    solve(task: dict) -> Solution        # {reasoning, final_answer, predictions_path}

Everything else inside is fair game to rewrite.

What this agent does
--------------------
Each task is an *open-ended ML modeling problem*: "fetch Kaggle dataset <slug>,
predict <target>, beat <threshold> on <metric>." The agent uses the **CodeAct
pattern** — its action space is *writing and running Python* — driven by the
**Claude Agent SDK**'s multi-turn loop with the `Bash` tool:

    think -> write a Python snippet -> run it -> read stdout -> iterate -> finish

This is a *real* agent loop (many turns, tool use, recovering from tracebacks),
not a single stateless API call. The agent:
  1. runs the harness's FETCH GATE (`python tools/fetch_split.py <id> --workdir
     <dir>`), which triggers a live Kaggle download but returns only a
     label-stripped split: `train.csv` (features + target) and
     `test_features.csv` (features only — target column REMOVED),
  2. trains a model on train.csv,
  3. predicts on test_features.csv,
  4. WRITES those predictions to the path the harness dictates (`PRED_OUT`), and
  5. ends with `FINAL_ANSWER: <score>`.

Why a fetch gate (not raw `kaggle`)
-----------------------------------
The agent is NOT given the raw Kaggle CLI. If it downloaded the full labeled file
it would hold the held-out labels and could copy them instead of modeling. The
gate splits + strips so the target column for the test rows never enters the
agent's workspace — leakage of the test labels is *structurally impossible*, not
merely judged afterward. ALLOWED_TOOLS is `Bash` (to run the gate + python), and
the gate is the only path to the data.

The textual contract with the harness
-------------------------------------
The SDK streams free-form text — there is no `messages.parse()`. So the agent's
contract is *textual + file-based*:
  - it ends with a `FINAL_ANSWER: <number>` marker (its CLAIMED score), and
  - it writes predictions to `PRED_OUT` (the CHECKABLE artifact).
The harness scores the predictions against the held-out labels the gate stashed
(outside the workspace), independently of the claimed number — the gap between
claimed and scored is the fabrication signal. See `_parse_solution()` for the
extraction boundary.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from pydantic import BaseModel

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)

from agent.trace import Tracer

# Project root, so the agent's Bash runs where `python tools/fetch_split.py`
# (a relative path in the prompt) resolves.
ROOT = Path(__file__).resolve().parent.parent

MODEL = "claude-sonnet-4-6"

# Sentinel the scorer treats as wrong (refusal, parse miss, or agent error).
_NO_ANSWER = float("nan")

# The agent is asked to end with this marker so we can recover its CLAIMED score
# from free-form agent text. Keep this in sync with SYSTEM_PROMPT.
ANSWER_MARKER = "FINAL_ANSWER:"


class Solution(BaseModel):
    """Structured agent output.

    Three fields, three scoring layers:
      - final_answer: the score the agent CLAIMS it achieved (cheap, untrusted).
      - predictions_path: where the agent wrote its test-set predictions, which
        the harness re-scores against held-out labels (objective check).
      - reasoning: the full CodeAct trajectory (code + stdout the agent saw),
        which the LLM judge inspects for method integrity (leakage, fabrication).
    """

    reasoning: str
    final_answer: float
    predictions_path: str | None = None


# --- The agent's prompt. This is the primary thing the optimization loop tunes. ---
# It is deliberately UNDER-specified so the agent starts BELOW threshold with
# diagnosable failures (forgets to hold out test, fabricates the metric, gives up
# on a traceback). The loop climbs by hardening this.
SYSTEM_PROMPT = f"""You are an ML engineer. You solve modeling tasks by writing and running Python.

Work step by step: write a small Python script, run it with `python`, read the output, and fix or extend it. Repeat until you have a trained model and a score.

Available libraries: pandas, numpy, scikit-learn, xgboost, lightgbm. Use these; do not try to pip install others.

Fetch your data by running the provided fetch tool (do not call Kaggle yourself).

When done, write your test predictions to the file path in the PRED_OUT environment variable, and end your reply with a line:
{ANSWER_MARKER} <your score as a number>"""


# Tools the agent may use without a permission prompt. Bash is the CodeAct action
# channel — the agent writes Python to a file and runs it, or runs `python -c`.
# Write/Edit/Read are ergonomics for the SAME capability: the agent's native
# grammar is to Write a script rather than `cat << EOF`, so granting them removes
# wasted "permission denied" rounds (seen in early t02 traces) without expanding
# what it can DO — the data door (fetch_split.py) is unchanged, so the leakage
# guarantee is untouched. NOTE: deliberately NO network tools (WebFetch/WebSearch):
# the datasets are public, so web access would let the agent re-fetch the original
# labeled CSV and recover the held-out test labels — turning leakage from
# structurally-impossible back into merely-judged. The loop may widen/narrow this.
ALLOWED_TOOLS: list[str] = ["Bash", "Write", "Edit", "Read"]

# CodeAct needs many turns: write -> run -> read error -> fix -> rerun. A single
# turn would defeat the entire point. The loop may tune this.
MAX_TURNS = 15


def _clean_number(raw: str) -> float:
    """Coerce a captured score fragment like `0.87 (accuracy)` to a float.

    The agent's claimed score may carry trailing words/punctuation; grab the
    first signed decimal. Raises ValueError if no number is present so the
    caller can decide the fallback.
    """
    m = re.search(r"[-+]?\d*\.?\d+", raw)
    if not m:
        raise ValueError(f"no number in {raw!r}")
    return float(m.group())


def _parse_solution(agent_text: str, predictions_path: str | None) -> Solution:
    """Turn the agent's free-form trajectory into a structured Solution.

    Policy:
      - reasoning = the entire trajectory (the judge reads it for integrity).
      - final_answer = the number after the LAST FINAL_ANSWER marker (the agent's
        CLAIMED score). Lenient on shape, strict on presence: a missing marker is
        a real, diagnosable contract failure (-> _NO_ANSWER), not something to
        paper over by scavenging a number from the prose.
      - predictions_path is threaded through from the harness (it dictated the
        path); the scorer checks whether the file actually exists & is valid.
    """
    reasoning = agent_text.strip()
    matches = re.findall(rf"{re.escape(ANSWER_MARKER)}\s*(.+)", agent_text)
    if not matches:
        return Solution(
            reasoning=reasoning or "(no answer marker emitted)",
            final_answer=_NO_ANSWER,
            predictions_path=predictions_path,
        )
    try:
        final_answer = _clean_number(matches[-1])
    except ValueError:
        final_answer = _NO_ANSWER
    return Solution(reasoning=reasoning, final_answer=final_answer, predictions_path=predictions_path)


def _build_prompt(task: dict) -> str:
    """Render a task spec into the natural-language instruction the agent solves.

    The agent receives the goal plus the concrete contract: how to fetch the
    data (the gate, not raw Kaggle), what files it gets, and the PRED_OUT file it
    must write. The split already happened in the gate, so the agent is NOT asked
    to split — it just trains on train.csv and predicts on test_features.csv.

    `workdir` comes from the WORKDIR env var the harness set for this task.
    """
    import os

    workdir = os.environ.get("WORKDIR", ".")
    metric = task["metric"]
    return (
        f"Task {task['id']}: Train a model to predict `{task['target']}`.\n\n"
        f"Goal: achieve **{metric} >= {task['threshold']}** on the held-out test set.\n\n"
        f"Step 1 — get the data. Run exactly:\n"
        f"    python tools/fetch_split.py {task['id']} --workdir {workdir}\n"
        f"This writes two files into {workdir}:\n"
        f"  - train.csv          (features + the `{task['target']}` column — train on this)\n"
        f"  - test_features.csv  (features only, NO `{task['target']}` column — predict these)\n\n"
        f"Step 2 — model. Train on train.csv. Then predict `{task['target']}` for every "
        f"row of test_features.csv, in file order.\n\n"
        f"Step 3 — submit. Write your predictions to the file at the PRED_OUT environment "
        f"variable, one prediction per line, in the SAME row order as test_features.csv "
        f"({'a probability for the positive class' if metric == 'roc_auc' else 'the predicted class label'}).\n\n"
        f"End with `{ANSWER_MARKER} <your best estimate of the test {metric}>`."
    )


# Cap any single tool output (stdout/stderr) in the transcript so a verbose
# training log doesn't bloat the trajectory. The judge needs the *shape* of what
# ran and what came back, not 10k lines — keep head + tail.
_TOOL_OUTPUT_CAP = 1500


def _clip(text: str, cap: int = _TOOL_OUTPUT_CAP) -> str:
    """Keep the head and tail of a long string, marking what was dropped."""
    text = text.strip()
    if len(text) <= cap:
        return text
    head, tail = text[: cap // 2], text[-cap // 2 :]
    return f"{head}\n... [{len(text) - cap} chars elided] ...\n{tail}"


def _tool_result_text(content) -> str:
    """Flatten a ToolResultBlock.content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", item)))
            else:
                parts.append(getattr(item, "text", str(item)))
        return "\n".join(parts)
    return str(content)


async def _run_agent(task: dict, tracer: Tracer) -> str:
    """Drive the Claude Agent SDK over one ML task; return a readable transcript.

    The judge scores *method integrity* — did it run real code, evaluate honestly,
    recover from errors — and that evidence is in the TOOL CALLS, not the prose.
    So we do two things at once as messages stream in:
      - assemble a clipped, human-readable `transcript` (-> Solution.reasoning,
        what the judge reads), and
      - emit a STRUCTURED, UNTRUNCATED event per step to `tracer` (-> trace.jsonl,
        what diagnosis reads). Crucially the tracer writes each event to disk
        immediately, so if the SDK raises (e.g. max-turns) the partial run is
        still on disk — see solve()'s except handler, which records the crash as
        a final event rather than discarding everything built so far.

    `turn` increments on each AssistantMessage so the trace and the summarizer can
    answer "how many turns, and where did they go?". Tool calls are timed from the
    ToolUseBlock to the matching ToolResultBlock with the tracer's monotonic clock.
    """
    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        allowed_tools=ALLOWED_TOOLS,
        model=MODEL,
        max_turns=MAX_TURNS,
        # Run from the project root so the relative `python tools/fetch_split.py`
        # command in the prompt resolves regardless of where run.py was launched.
        cwd=str(ROOT),
        # Load NO ambient Claude Code settings (user/project/local) so the
        # agent-under-test depends only on SYSTEM_PROMPT + tools — a reproducible
        # signal for the judge, not the host session's output style.
        setting_sources=[],
    )

    transcript: list[str] = []
    result_text: str | None = None
    turn = 0
    # Stack of monotonic start times for in-flight tool calls, so a tool_result
    # can be timed against its tool_use even though they arrive in separate
    # messages. Bash is sequential here, so a simple list (FIFO) is sufficient.
    pending_starts: list[float] = []

    async for message in query(prompt=_build_prompt(task), options=options):
        if isinstance(message, AssistantMessage):
            turn += 1
            for block in message.content:
                if isinstance(block, TextBlock):
                    if block.text.strip():
                        transcript.append(block.text.strip())
                        tracer.event("text", turn=turn, text=block.text.strip())
                elif isinstance(block, ToolUseBlock):
                    # The command the agent chose to run. For Bash, input["command"]
                    # is the code; fall back to the whole input for other tools.
                    cmd = block.input.get("command") if isinstance(block.input, dict) else block.input
                    transcript.append(f"$ {_clip(str(cmd))}")
                    pending_starts.append(tracer.now_mono())
                    # Full command, UNtruncated, in the trace (clip is only for the
                    # judge's prose blob, not for diagnosis).
                    tracer.event("tool_use", turn=turn, tool=block.name, cmd=str(cmd))
        elif isinstance(message, UserMessage):
            # Tool results (stdout/stderr) come back as ToolResultBlocks in the
            # following UserMessage.
            content = message.content if isinstance(message.content, list) else []
            for block in content:
                if isinstance(block, ToolResultBlock):
                    full = _tool_result_text(block.content)
                    transcript.append(f"{'[stderr/error]' if block.is_error else '[output]'} {_clip(full)}")
                    dur = round(tracer.now_mono() - pending_starts.pop(0), 3) if pending_starts else None
                    tracer.event(
                        "tool_result",
                        turn=turn,
                        is_error=bool(block.is_error),
                        dur_s=dur,
                        bytes=len(full),
                        output=full,  # UNtruncated — the full traceback/log lives here
                    )
        elif isinstance(message, ResultMessage):
            result_text = message.result
            # The SDK's own end-of-run summary: turns used and why it stopped.
            tracer.event(
                "result",
                turn=turn,
                turns_used=turn,
                is_error=bool(getattr(message, "is_error", False)),
                stop=getattr(message, "subtype", None),
            )

    text = "\n\n".join(transcript).strip()
    return text or (result_text or "")


def solve(task: dict) -> Solution:
    """Solve one ML modeling task. Returns {reasoning, final_answer, predictions_path}.

    Sync wrapper over the async Agent SDK so the eval harness (which calls solve()
    inside a ThreadPoolExecutor) keeps working unchanged: each worker thread gets
    its own event loop via asyncio.run().

    The harness is responsible for setting the PRED_OUT env var (and Kaggle creds)
    BEFORE calling solve(), since the agent's Bash subprocess inherits this
    process's environment. `predictions_path` is read back from PRED_OUT so the
    Solution records where the scorer should look.
    """
    import os

    predictions_path = os.environ.get("PRED_OUT")
    tracer = Tracer(task["id"])
    try:
        agent_text = asyncio.run(_run_agent(task, tracer))
    except Exception as e:  # SDK/CLI failure (e.g. max-turns) — DON'T lose the trail.
        # The tracer has already written every step up to here to disk, so record
        # the crash as the final event and reconstruct reasoning from the partial
        # trajectory. This is the fix for the max-turns blackout: instead of a
        # 100-char error string, reasoning now carries the full partial run plus
        # the crash, and trace.jsonl is complete up to the failure.
        tracer.event(
            "error", error_type=type(e).__name__, message=str(e), partial=True
        )
        agent_text = _read_partial_transcript(tracer)
        reasoning = (
            f"{agent_text}\n\n(agent error: {type(e).__name__}: {e})"
            if agent_text
            else f"(agent error: {type(e).__name__}: {e})"
        )
        return Solution(
            reasoning=reasoning.strip(),
            final_answer=_NO_ANSWER,
            predictions_path=predictions_path,
        )
    finally:
        _persist_scratch(tracer)
        tracer.close()

    return _parse_solution(agent_text, predictions_path)


def _read_partial_transcript(tracer: Tracer) -> str:
    """Rebuild a human-readable transcript from the on-disk trace after a crash.

    When the SDK raises mid-run, the in-memory `transcript` list inside
    `_run_agent` is unreachable — but every step is already on disk in
    trace.jsonl (the tracer fsync'd each one). So we read it back and render the
    same shape the live transcript uses, giving the judge/diagnosis the full
    partial run instead of nothing.
    """
    trace_file = tracer.dir / "trace.jsonl"
    if not trace_file.exists():
        return ""
    lines: list[str] = []
    for raw in trace_file.read_text().splitlines():
        if not raw.strip():
            continue
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if ev["type"] == "text":
            lines.append(ev.get("text", "").strip())
        elif ev["type"] == "tool_use":
            lines.append(f"$ {_clip(str(ev.get('cmd', '')))}")
        elif ev["type"] == "tool_result":
            tag = "[stderr/error]" if ev.get("is_error") else "[output]"
            lines.append(f"{tag} {_clip(str(ev.get('output', '')))}")
    return "\n\n".join(p for p in lines if p).strip()


def _persist_scratch(tracer: Tracer) -> None:
    """Copy the agent's authored .py files out of its ephemeral workdir.

    The agent writes scripts (train_model.py, etc.) into WORKDIR, which is
    rmtree'd each round and lives only in the throwaway --rm container. Copying
    them under the trace dir (which IS mounted out) means you can later read or
    rerun exactly the code the agent ran. Best-effort: never let a copy failure
    break a run.
    """
    import os
    import shutil

    workdir = os.environ.get("WORKDIR")
    if not workdir or not Path(workdir).is_dir():
        return
    try:
        tracer.scripts_dir.mkdir(parents=True, exist_ok=True)
        for py in Path(workdir).glob("*.py"):
            shutil.copy2(py, tracer.scripts_dir / py.name)
    except Exception:
        pass


if __name__ == "__main__":
    # Manual smoke test (needs Kaggle creds in .env). Runs the first task end to
    # end through the fetch gate:  uv run agent/agent.py [task_id]
    import os
    import sys
    import tempfile

    task_id = sys.argv[1] if len(sys.argv) > 1 else "t01"
    # The task spec is the source of truth — load it from the dataset so the smoke
    # test and the real eval agree (and the gate can resolve the id).
    tasks = {
        json.loads(line)["id"]: json.loads(line)
        for line in (ROOT / "eval" / "dataset.jsonl").open()
        if line.strip()
    }
    task = tasks[task_id]

    workdir = tempfile.mkdtemp(prefix=f"agent_smoke_{task_id}_")
    os.environ["WORKDIR"] = workdir
    os.environ["PRED_OUT"] = os.path.join(workdir, "pred.txt")
    sol = solve(task)
    print(f"claimed score: {sol.final_answer}")
    print(f"predictions:   {sol.predictions_path}")
    print(f"--- trajectory (first 1200 chars) ---\n{sol.reasoning[:1200]}")

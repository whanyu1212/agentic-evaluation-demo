"""Structured, crash-safe step tracing for the CodeAct agent.

WHY THIS EXISTS
---------------
The whole optimization loop diagnoses failures from one signal: the agent's
trajectory. But the old trajectory was a flat string assembled *and then
returned* by `_run_agent` — so when the SDK raised (the max-turns case), that
in-memory transcript was unreachable and the most informative failures
(t03/t05) collapsed to a 100-char error string. You could see THAT the agent
ran out of turns, never WHAT it spent them on.

This module fixes that by making the trace an **incremental, on-disk event
stream**: one JSON object per step, appended and fsync'd the instant the step
happens. A crash can no longer take the history with it — the trace on disk is
always complete up to the failure, and the failure itself is the last line.

THE EVENT SCHEMA (one JSON object per line in trace.jsonl)
----------------------------------------------------------
Every event has:
    seq    : int     monotonic event counter (0-based), so ordering survives
                     even if two events share a timestamp.
    turn   : int     the agent turn this belongs to (assistant turns increment).
    type   : str     "text" | "tool_use" | "tool_result" | "result" | "error"
    t      : float   seconds since trace start (wall-clock delta), for a timeline.
    ts     : float   absolute unix time, to correlate with external logs.

Type-specific fields:
    text         -> text
    tool_use     -> tool, cmd            (cmd = the Bash command, untruncated)
    tool_result  -> exit, dur_s, bytes, is_error, output  (output UNtruncated)
    result       -> turns_used, stop, claimed_score?  (the SDK ResultMessage)
    error        -> error_type, message, partial  (the crash that ended the run)

`dur_s` on a tool_result is measured from the matching tool_use via a monotonic
clock (immune to NTP steps), so step durations are trustworthy; `ts` uses the
wall clock for human/external correlation. Both on purpose.

This module is pure infrastructure — NOT the mutation surface. The optimization
loop tunes `agent.py`'s prompt/budget; it should not need to touch this.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def trace_root() -> Path:
    """Where per-task trace dirs live: <results>/traces/.

    Anchored to OUTPUTS_PATH's parent — the ONE directory mounted out of the
    container (run-in-docker.sh mounts eval/results and sets
    OUTPUTS_PATH=.../results/outputs.jsonl). So traces land beside outputs.jsonl
    and survive `docker run --rm`. Falls back to eval/results/ for a bare
    (non-Docker) `uv run`.
    """
    outputs = os.environ.get("OUTPUTS_PATH")
    base = Path(outputs).resolve().parent if outputs else (
        Path(__file__).resolve().parent.parent / "eval" / "results"
    )
    return base / "traces"


class Tracer:
    """Append-only, crash-safe event writer for one task's run.

    Usage:
        tr = Tracer(task_id="t03")
        tr.event("tool_use", turn=1, tool="Bash", cmd="python x.py")
        tr.event("tool_result", turn=1, exit=1, dur_s=4.1, output="...", is_error=True)
        ...
        tr.close()

    Each `event()` writes one line and fsyncs it, so the file on disk is current
    even if the process dies on the very next statement. The matching scratch
    dir (scripts/) is where agent.py copies the agent's authored .py files.
    """

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.dir = trace_root() / task_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.scripts_dir = self.dir / "scripts"
        # Open in write mode: a fresh run starts a fresh trace (run.py already
        # wipes the workdir per round; the trace should match that round).
        self._fh = (self.dir / "trace.jsonl").open("w")
        self._seq = 0
        # monotonic for durations/deltas; wall clock for absolute correlation.
        self._t0_mono = time.monotonic()
        self._t0_wall = time.time()

    def event(self, type: str, *, turn: int = 0, **fields) -> None:
        """Append one event and flush+fsync it to disk immediately."""
        now_mono = time.monotonic()
        rec = {
            "seq": self._seq,
            "turn": turn,
            "type": type,
            "t": round(now_mono - self._t0_mono, 3),
            "ts": round(self._t0_wall + (now_mono - self._t0_mono), 3),
            **fields,
        }
        self._seq += 1
        self._fh.write(json.dumps(rec) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def now_mono(self) -> float:
        """Monotonic clock reading, for timing a tool call from use->result."""
        return time.monotonic()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

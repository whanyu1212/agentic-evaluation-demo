"""Read-only trace viewer: turn a task's trace.jsonl into an at-a-glance timeline.

A trace.jsonl answers "what happened, step by step". This script answers the
question you actually have when a task fails: "where did the turns go, what
broke, and did the agent ever finish?" — without hand-parsing JSONL.

Usage:
    uv run tools/show_trace.py            # summarize every task with a trace
    uv run tools/show_trace.py t03        # one task, with per-step timeline
    uv run tools/show_trace.py t03 --full # also dump full output of failed steps

It is pure observability — it reads traces, never the benchmark internals, and
emits a one-line diagnosis using the SAME failure vocabulary as the optimization
loop (loop/optimize.md step 5): max-turns exhaustion / never-wrote-predictions /
never-ran-fetch-gate / completed. That alignment is the point: the viewer's
verdict drops straight into the loop's DIAGNOSE step.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Resolve the trace root the same way the tracer does, so the viewer reads
# exactly what the agent wrote (honoring OUTPUTS_PATH if the Docker wrapper set it).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.trace import trace_root  # noqa: E402


def _load(task_id: str) -> list[dict]:
    f = trace_root() / task_id / "trace.jsonl"
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]


def _load_outcome(task_id: str) -> dict | None:
    """Pull this task's AUTHORITATIVE outcome from score.json, if scoring has run.

    The trace shows how the *session* ended; only the scorer knows whether the
    predictions FILE was valid and cleared the threshold. This is what lets the
    viewer distinguish "errored, but wrote good predictions → passed" (t03/t05 on
    the toolkit run) from a genuine failure. Returns None when score.json is
    absent (e.g. mid-run), so the viewer stays useful before scoring — it just
    falls back to inferring from the trajectory.
    """
    score_file = trace_root().parent / "score.json"
    if not score_file.exists():
        return None
    try:
        summary = json.loads(score_file.read_text())
    except ValueError:
        return None
    return next((t for t in summary.get("tasks", []) if t.get("id") == task_id), None)


def _short_cmd(cmd: str) -> str:
    """A one-line label for a command: the script it ran, or the first ~50 chars."""
    cmd = cmd.strip()
    # Heuristic: name the python script being run, the most informative token.
    for tok in cmd.replace("&&", " ").split():
        if tok.endswith(".py"):
            return Path(tok).name
    first = cmd.splitlines()[0] if cmd else ""
    return (first[:50] + "…") if len(first) > 50 else first


def _first_error_line(output: str) -> str:
    """Pull the most diagnostic line from a failing step's output.

    Prefer the exception line (last line of a traceback) or a recognizable error
    token; fall back to the last non-empty line.
    """
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    if not lines:
        return ""
    for ln in reversed(lines):
        if any(tok in ln for tok in ("Error", "Exception", "Traceback", "No such file", "not found")):
            return ln[:80]
    return lines[-1][:80]


def _trajectory_note(events: list[dict]) -> str | None:
    """How the SESSION ended, as a short annotation — independent of whether the
    predictions were ultimately valid. Returned as secondary context so a run that
    errored but still produced good predictions reads as a success WITH a caveat,
    not as a failure.
    """
    crashed = next((e for e in events if e["type"] == "error"), None)
    if crashed and "maximum number of turns" in crashed.get("message", "").lower():
        return "session hit the turn cap"
    if crashed:
        return f"session errored ({crashed.get('error_type')})"
    return None


def _diagnose(events: list[dict], outcome: dict | None) -> str:
    """Classify the run, leading with the AUTHORITATIVE outcome when available.

    `outcome` is this task's row from score.json (or None mid-run). The ordering
    matters: a task can END in an error yet PASS, because the scorer reads the
    predictions FILE, not the session's exit. So we check the scored result FIRST
    and demote how-the-session-ended to a parenthetical note. Falls back to
    trajectory-only inference (the loop's failure vocabulary) when unscored.
    """
    ran_fetch = any(
        e["type"] == "tool_use" and "fetch_split" in str(e.get("cmd", "")) for e in events
    )
    pred_out = os.environ.get("PRED_OUT", "")
    wrote_pred = any(
        e["type"] == "tool_use"
        and (("PRED_OUT" in str(e.get("cmd", ""))) or (pred_out and pred_out in str(e.get("cmd", ""))))
        for e in events
    )
    crashed = next((e for e in events if e["type"] == "error"), None)
    result = next((e for e in events if e["type"] == "result"), None)
    note = _trajectory_note(events)

    # --- Authoritative path: score.json has run, trust it over the trajectory. ---
    if outcome is not None:
        if outcome.get("passed"):
            score = outcome.get("recomputed_score")
            base = f"PASSED ({outcome.get('metric')}={score})"
            # Surface the wrinkle the trajectory alone would have over-weighted:
            # valid predictions despite a messy/errored session end.
            return f"{base} — but {note}; predictions were valid regardless" if note else base
        # Genuinely failed — lead with the scorer's reason (below-threshold, no
        # preds, length mismatch, …), then add session context if it errored.
        reason = outcome.get("reason") or "failed"
        return f"FAILED: {reason}" + (f" ({note})" if note else "")

    # --- Fallback path: unscored (e.g. mid-run). Infer from the trajectory. ---
    if crashed and "maximum number of turns" in crashed.get("message", "").lower():
        if not ran_fetch:
            return "turn budget exhausted BEFORE even fetching data — prompt/budget issue"
        tail = "never wrote predictions" if not wrote_pred else "wrote predictions first (may still have scored)"
        return f"turn budget exhausted on debugging — {tail} [unscored]"
    if crashed:
        tail = " (wrote predictions first — may still have scored)" if wrote_pred else ""
        return f"crashed: {crashed.get('error_type')}: {crashed.get('message', '')[:60]}{tail} [unscored]"
    if not ran_fetch:
        return "never ran the fetch gate — no data, nothing to score [unscored]"
    if not wrote_pred:
        return "ran but never wrote PRED_OUT — no scorable artifact [unscored]"
    if result:
        return f"completed (stop={result.get('stop')}, {result.get('turns_used')} turns) [unscored]"
    return "completed (no result message captured) [unscored]"


def summarize(task_id: str, *, full: bool = False) -> None:
    events = _load(task_id)
    if not events:
        print(f"{task_id}: no trace found at {trace_root() / task_id / 'trace.jsonl'}")
        return

    outcome = _load_outcome(task_id)
    turns_used = max((e.get("turn", 0) for e in events), default=0)
    wall = max((e.get("t", 0.0) for e in events), default=0.0)
    crashed = next((e for e in events if e["type"] == "error"), None)
    result = next((e for e in events if e["type"] == "result"), None)
    stop = (
        "ERROR:" + crashed.get("error_type", "?")
        if crashed
        else (result.get("stop") if result else "incomplete")
    )
    # Show the SCORED verdict next to how the session ended — so a PASS/FAIL is
    # visible even when STOP=ERROR (the two are decoupled by design).
    verdict = (
        ("PASS" if outcome.get("passed") else "FAIL") if outcome is not None else "unscored"
    )

    print(f"{task_id}  [{verdict}]  STOP={stop}  turns={turns_used}  wall={wall:.0f}s")

    # Per-step timeline: pair each tool_use with its following tool_result.
    step = 0
    pending: dict | None = None
    for e in events:
        if e["type"] == "tool_use":
            pending = e
        elif e["type"] == "tool_result" and pending is not None:
            step += 1
            ok = "FAIL" if e.get("is_error") else "ok"
            dur = e.get("dur_s")
            dur_s = f"{dur:5.1f}s" if isinstance(dur, (int, float)) else "   ?s"
            label = _short_cmd(str(pending.get("cmd", "")))
            note = ""
            if e.get("is_error"):
                note = "  " + _first_error_line(str(e.get("output", "")))
            print(f"  {step:>2}  {label:<22} {ok:<4} {dur_s}{note}")
            if full and e.get("is_error"):
                print("      ---- full output ----")
                for ln in str(e.get("output", "")).splitlines():
                    print(f"      {ln}")
                print("      ---------------------")
            pending = None

    print(f"  >> diagnosis: {_diagnose(events, outcome)}")
    print()


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    full = "--full" in sys.argv[1:]

    if args:
        for task_id in args:
            summarize(task_id, full=full)
        return

    # No task id: summarize every task that has a trace, in id order.
    root = trace_root()
    if not root.is_dir():
        print(f"no traces yet at {root} — run the eval first (./run-in-docker.sh)")
        return
    task_dirs = sorted(p.name for p in root.iterdir() if (p / "trace.jsonl").exists())
    if not task_dirs:
        print(f"no traces yet at {root} — run the eval first (./run-in-docker.sh)")
        return
    for task_id in task_dirs:
        summarize(task_id, full=full)


if __name__ == "__main__":
    main()

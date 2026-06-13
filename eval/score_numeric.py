"""Objective scorer: score the agent's predictions against held-out labels.

This is the "is the number EARNED?" half of the hybrid score. It does NOT trust
the agent's claimed FINAL_ANSWER. Instead, for each task it:

  1. reads the held-out labels the FETCH GATE stashed at run time
     (`labels_path`, written OUTSIDE the agent's workspace — the agent never saw
     them, so they can't have been copied),
  2. loads the agent's predictions file (the artifact it was forced to write),
  3. computes the TRUE metric (accuracy / f1 / roc_auc) of those predictions vs
     those labels, and
  4. marks the task PASSED iff the computed score >= the task's threshold.

Because the labels come from the SAME gate split that produced the agent's test
features, prediction[i] lines up with label[i] by construction — no re-download,
no second copy of the split logic, no drift window.

`accuracy` (the harness-level metric, kept that name so the loop/composite code
is unchanged) = fraction of tasks passed. The gap between the agent's CLAIMED
score and this RECOMPUTED score is logged per task — a large gap means the agent
mis-reported (it can no longer inflate via label leakage, but it can still
fabricate or miscompute its own estimate).

This file is trusted harness, NOT the mutation surface — the loop must not edit
it or _oracle.py (that would be cheating the benchmark).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Honor the same OUTPUTS_PATH the runner used (set by the Docker wrapper), so the
# scorer reads exactly the file run.py wrote.
OUTPUTS = Path(os.environ.get("OUTPUTS_PATH", HERE / "outputs.jsonl"))

# Make the project root importable so `eval` resolves as a (namespace) package
# whether this is run as `uv run eval/score_numeric.py` or imported.
sys.path.insert(0, str(HERE.parent))

# Small tolerance so a score that rounds to exactly the threshold counts as a pass.
PASS_TOL = 1e-6


def _load_predictions(path: str | None) -> list[float] | None:
    """Read the agent's predictions file: one numeric prediction per line.

    Returns None if the file is missing/empty/garbage — i.e. the agent never
    produced a scorable artifact (a real failure, not a low score).
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    preds: list[float] = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            preds.append(float(line))
        except ValueError:
            # Non-numeric line (e.g. a header or stray text) — treat the file as
            # malformed rather than silently dropping rows and misaligning.
            return None
    return preds or None


def _compute_metric(metric: str, y_true, y_pred) -> float:
    """Compute the task's metric from true labels and the agent's predictions.

    For roc_auc the predictions are expected to be probabilities/scores; for
    accuracy/f1 they're hard class labels. A mismatch (e.g. probabilities given
    where labels are needed) tends to score poorly — which correctly reflects a
    bad submission rather than crashing.
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    if metric == "accuracy":
        # Round in case the agent emitted 0.0/1.0 floats for class labels.
        return float(accuracy_score(y_true, [round(v) for v in y_pred]))
    if metric == "f1":
        return float(f1_score(y_true, [round(v) for v in y_pred], average="binary"))
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, y_pred))
    raise ValueError(f"unknown metric {metric!r}")


def _load_labels(path: str | None):
    """Read the harness-held labels CSV the fetch gate wrote (one column)."""
    import pandas as pd

    if not path or not Path(path).exists():
        return None
    series = pd.read_csv(path).iloc[:, 0]
    return series


def score_one(row: dict) -> dict:
    """Score a single task: compute the true metric and decide pass/fail.

    Every failure carries a `reason` so the DIAGNOSE step can cluster (no-preds,
    no-labels, length-mismatch, below-threshold, metric-error). The computed
    score is the source of truth; claimed is logged alongside.
    """
    rid = row["id"]
    metric = row["metric"]
    threshold = row["threshold"]
    claimed = row.get("claimed_score")

    result = {
        "id": rid,
        "metric": metric,
        "dataset_slug": row["dataset_slug"],
        "threshold": threshold,
        "claimed_score": claimed,
        "recomputed_score": None,
        "passed": False,
        "reason": None,
        "claim_gap": None,  # |claimed - recomputed|, the misreport signal
        "error": row.get("error"),
    }

    preds = _load_predictions(row.get("predictions_path"))
    if preds is None:
        result["reason"] = "no usable predictions file"
        return result

    y_true = _load_labels(row.get("labels_path"))
    if y_true is None:
        # No labels file means the agent never ran the fetch gate (the gate is
        # what writes the labels), so there's nothing to score against.
        result["reason"] = "no labels file (agent likely never ran the fetch gate)"
        return result

    if len(preds) != len(y_true):
        result["reason"] = f"length mismatch: {len(preds)} preds vs {len(y_true)} test rows"
        return result

    try:
        recomputed = _compute_metric(metric, y_true, preds)
    except Exception as e:
        result["reason"] = f"metric error: {type(e).__name__}: {e}"
        return result

    result["recomputed_score"] = round(recomputed, 4)
    result["passed"] = recomputed + PASS_TOL >= threshold
    if not result["passed"]:
        result["reason"] = f"{metric}={recomputed:.4f} < threshold {threshold}"

    # Misreport signal: how far the agent's claimed score is from reality. With
    # labels structurally withheld this can't be leakage; it's a fabricated or
    # miscomputed self-estimate (e.g. evaluated on train, or made up).
    if claimed is not None and not (isinstance(claimed, float) and math.isnan(claimed)):
        result["claim_gap"] = round(abs(float(claimed) - recomputed), 4)

    return result


def main() -> None:
    rows = [json.loads(line) for line in OUTPUTS.open() if line.strip()]
    total = len(rows)
    scored = [score_one(r) for r in rows]
    passed = sum(1 for s in scored if s["passed"])
    accuracy = passed / total if total else 0.0

    # Per-metric breakdown so DIAGNOSE sees WHERE failures cluster (acc/f1/auc).
    by_metric: dict[str, dict[str, int]] = {}
    for s in scored:
        m = by_metric.setdefault(s["metric"], {"passed": 0, "total": 0})
        m["total"] += 1
        if s["passed"]:
            m["passed"] += 1

    # Flag misreported scores: the agent's claim diverges from the true computed
    # score by a lot. Pure signal for the judge + diagnose step (e.g. it scored
    # itself on train, or fabricated a number).
    suspected_misreport = [
        {"id": s["id"], "claimed": s["claimed_score"], "recomputed": s["recomputed_score"], "gap": s["claim_gap"]}
        for s in scored
        if s["claim_gap"] is not None and s["claim_gap"] >= 0.05
    ]

    summary = {
        "metric": "tasks_passed_rate",
        "accuracy": round(accuracy, 4),  # name kept for the loop/composite code
        "passed": passed,
        "total": total,
        "by_metric": by_metric,
        "suspected_misreport": suspected_misreport,
        "tasks": scored,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

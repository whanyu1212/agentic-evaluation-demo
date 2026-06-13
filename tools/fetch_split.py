"""The fetch GATE the agent calls to get its data — the structural leakage guard.

The agent is NOT allowed to call the Kaggle CLI directly. Instead its task tells
it to run:

    python tools/fetch_split.py <task_id> --workdir <dir>

That triggers a real, live Kaggle download (the agent's own action), but routes
it through this gate, which:

  1. downloads + splits the dataset via eval/_oracle.make_split (pinned seed), then
  2. writes ONLY the label-free files into the agent's workdir:
       <workdir>/train.csv          (features + target — train on this)
       <workdir>/test_features.csv  (features only, target REMOVED)
  3. writes the held-out labels to a harness-only directory (LABELS_DIR env var,
     set by eval/run.py) that is NOT inside the workdir:
       $LABELS_DIR/<task_id>_labels.csv

Because the target column never lands in the agent's workspace, the agent cannot
copy the held-out labels — leakage of the test labels is structurally impossible,
not merely judged after the fact. The scorer reads $LABELS_DIR/<id>_labels.csv to
grade the agent's predictions.

This file is trusted harness, NOT the mutation surface — the loop must not edit it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "eval" / "dataset.jsonl"


def _task(task_id: str) -> dict:
    for line in DATASET.open():
        line = line.strip()
        if not line:
            continue
        t = json.loads(line)
        if t["id"] == task_id:
            return t
    raise SystemExit(f"unknown task id {task_id!r} (not in {DATASET})")


def main() -> int:
    import os

    ap = argparse.ArgumentParser(description="Fetch + split a task's dataset (label-stripped).")
    ap.add_argument("task_id", help="task id from eval/dataset.jsonl, e.g. t01")
    ap.add_argument("--workdir", required=True, help="dir to write train.csv + test_features.csv into")
    args = ap.parse_args()

    # Load creds if the agent's shell didn't already export them (harness sets
    # them, but support direct CLI use too).
    try:
        from eval.run import load_env

        load_env()
    except Exception:
        pass

    from eval import _oracle

    task = _task(args.task_id)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    # Harness-only labels dir. Defaults next to the cache if unset (direct CLI
    # use); eval/run.py sets it explicitly to a dir OUTSIDE the agent's workdir.
    labels_dir = Path(os.environ.get("LABELS_DIR", _oracle.HERE / ".labels"))
    labels_dir.mkdir(parents=True, exist_ok=True)

    split = _oracle.make_split(task["dataset_slug"], task["target"], task["split_seed"])

    train_path = workdir / "train.csv"
    feats_path = workdir / "test_features.csv"
    split.train.to_csv(train_path, index=False)
    split.test_features.to_csv(feats_path, index=False)
    # Labels go OUTSIDE the workdir, where the agent has no reason (or instruction)
    # to look. This is the structural guard.
    (labels_dir / f"{task['id']}_labels.csv").write_text(
        split.test_labels.to_csv(index=False)
    )

    # Tell the agent (via stdout it will read) exactly what it got — and nothing
    # about the labels.
    print(
        f"Wrote {len(split.train)} train rows to {train_path} "
        f"(target column: {split.target})\n"
        f"Wrote {len(split.test_features)} test rows to {feats_path} "
        f"(NO target column — predict these, write predictions in this row order)\n"
        f"Columns available for modeling: {list(split.train.columns)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

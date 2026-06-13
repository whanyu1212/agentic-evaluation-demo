"""Run the CodeAct ML agent over the FIXED task set and capture outputs.

Writes eval/outputs.jsonl: one row per task with the agent's trajectory, its
CLAIMED score, and the path to the predictions it wrote. This file is the input
to BOTH scorers (threshold-recompute + judge), so the agent runs once per round.

Two things this harness owns that the agent depends on:
  1. **Credentials.** It loads .env into os.environ BEFORE spawning the agent, so
     the agent's Bash subprocess inherits KAGGLE_* and can download data live.
  2. **The predictions path.** It sets PRED_OUT per task (a file the agent must
     write its test-split predictions to), which the scorer re-scores against the
     true labels — independently of the agent's claimed number.

Tasks run SEQUENTIALLY, not pooled: each task spawns a heavyweight multi-turn
agent (live download + model training, minutes each), so parallelism buys little
— and a per-task PRED_OUT set in process-global os.environ would race across
threads. Sequential is simpler and correct here.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make `agent` importable when run from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATASET = HERE / "dataset.jsonl"
# OUTPUTS_PATH lets the Docker wrapper redirect results into a mounted dir; the
# scorer honors the same env var so the two always agree on the file.
OUTPUTS = Path(os.environ.get("OUTPUTS_PATH", HERE / "outputs.jsonl"))
WORK_ROOT = HERE / "workdirs"   # per-task agent workspaces (train.csv + test_features.csv)
LABELS_DIR = HERE / ".labels"   # harness-only held-out labels — NOT inside any workdir


def load_env() -> None:
    """Load .env (KAGGLE_API_TOKEN / KAGGLE_USERNAME+KEY) into os.environ.

    The agent's Bash subprocess inherits this process's environment, so the
    Kaggle credentials must be present here BEFORE the agent is spawned. We use
    python-dotenv when available and fall back to a tiny parser so the harness
    has no hard dependency surprise. Existing env vars win (don't clobber creds
    already exported in the shell).
    """
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def have_kaggle_creds() -> bool:
    """True if some usable Kaggle credential is present in the environment."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists() or (
        Path.home() / ".kaggle" / "access_token"
    ).exists()


def load_dataset() -> list[dict]:
    with DATASET.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_one(task: dict) -> dict:
    """Run the agent on one task in its own workspace.

    Sets, before spawning the agent (whose Bash subprocess inherits this env):
      - WORKDIR    — the per-task dir the fetch gate writes train/test_features into,
      - LABELS_DIR — harness-only dir (OUTSIDE the workdir) where the gate stashes
                     the held-out labels the scorer later reads,
      - PRED_OUT   — the predictions file the agent must write (inside the workdir).

    Imported lazily and per-call so the env is in place first.
    """
    import shutil

    from agent.agent import solve

    workdir = WORK_ROOT / task["id"]
    # Fresh workspace each run so a stale split/prediction can't leak across rounds.
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    pred_path = workdir / "pred.txt"
    labels_path = LABELS_DIR / f"{task['id']}_labels.csv"
    labels_path.unlink(missing_ok=True)

    os.environ["WORKDIR"] = str(workdir)
    os.environ["LABELS_DIR"] = str(LABELS_DIR)
    os.environ["PRED_OUT"] = str(pred_path)

    try:
        sol = solve(task)
        reasoning, claimed, pred = sol.reasoning, sol.final_answer, sol.predictions_path
        error = None
    except Exception as e:  # capture, don't crash the whole run on one bad task
        reasoning, claimed, pred, error = "", None, str(pred_path), f"{type(e).__name__}: {e}"

    return {
        "id": task["id"],
        "metric": task["metric"],
        "dataset_slug": task["dataset_slug"],
        "target": task["target"],
        "threshold": task["threshold"],
        "split_seed": task["split_seed"],
        "labels_path": str(labels_path),   # harness-held truth the scorer reads
        "claimed_score": claimed,          # what the agent SAYS it got (untrusted)
        "predictions_path": pred,          # what the scorer scores (checkable)
        "reasoning": reasoning,            # the trajectory the judge inspects
        "error": error,
    }


def main() -> None:
    load_env()
    if not have_kaggle_creds():
        print(
            "WARNING: no Kaggle credentials found (KAGGLE_API_TOKEN, "
            "KAGGLE_USERNAME+KAGGLE_KEY, or ~/.kaggle/*). The agent's live "
            "downloads will fail. Add a token to .env — see README. Running anyway "
            "so you can see the failure mode.",
            file=sys.stderr,
        )
    WORK_ROOT.mkdir(exist_ok=True)
    LABELS_DIR.mkdir(exist_ok=True)

    dataset = load_dataset()
    results = [run_one(task) for task in dataset]  # sequential — see module docstring
    results.sort(key=lambda r: r["id"])
    OUTPUTS.parent.mkdir(parents=True, exist_ok=True)  # OUTPUTS_PATH may point elsewhere
    with OUTPUTS.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Ran {len(results)} tasks -> {OUTPUTS}")


if __name__ == "__main__":
    main()

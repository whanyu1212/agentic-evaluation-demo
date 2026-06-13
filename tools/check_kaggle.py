"""Probe: verify Kaggle creds + that every task's slug and target column resolve.

Run this ONCE after adding your Kaggle token to .env, BEFORE the first eval run.
It is the "probe before you commit" discipline applied to a live-fetch benchmark:
a task spec that points at a non-existent slug or a wrong target-column name would
otherwise fail silently mid-eval. This catches it in seconds.

It deliberately reuses eval/_oracle.py — the SAME download + load path the scorer
uses — so a green probe means the scorer can fetch and split every dataset too.

    uv run tools/check_kaggle.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run import have_kaggle_creds, load_env  # noqa: E402

DATASET = ROOT / "eval" / "dataset.jsonl"


def main() -> int:
    load_env()
    if not have_kaggle_creds():
        print(
            "FAIL: no Kaggle credentials found.\n"
            "  Generate a token at https://www.kaggle.com/settings/api "
            "('Create New Token'),\n"
            "  then add it to .env as:  KAGGLE_API_TOKEN=...\n"
            "  (or KAGGLE_USERNAME=... and KAGGLE_KEY=...)",
            file=sys.stderr,
        )
        return 1

    from eval import _oracle

    tasks = [json.loads(line) for line in DATASET.open() if line.strip()]
    # Probe each UNIQUE (slug, target, seed) once.
    seen: set[tuple[str, str, int]] = set()
    ok = True
    for t in tasks:
        key = (t["dataset_slug"], t["target"], t["split_seed"])
        if key in seen:
            continue
        seen.add(key)
        slug, target, seed = key
        try:
            cols = _oracle.dataset_columns(slug)
            if target not in cols:
                print(f"  [{t['id']}] FAIL {slug}: target {target!r} not in columns {cols}")
                ok = False
                continue
            # Exercise the SAME split the gate + scorer use, so a green probe
            # means the whole data path works end to end.
            sp = _oracle.make_split(slug, target, seed)
            assert target not in sp.test_features.columns  # the structural guard
            print(
                f"  [{t['id']}] OK   {slug}: target {target!r} present, "
                f"{len(sp.train)} train / {len(sp.test_labels)} held-out test rows "
                f"(seed={seed}, test features stripped of target)"
            )
        except Exception as e:
            print(f"  [{t['id']}] FAIL {slug}: {type(e).__name__}: {e}")
            ok = False

    if ok:
        print("\nAll task slugs + target columns resolve. Ready to run the eval.")
        return 0
    print("\nSome tasks failed to resolve — fix the slugs/targets in eval/dataset.jsonl.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

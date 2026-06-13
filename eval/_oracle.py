"""Shared oracle: download a Kaggle dataset and produce the train/test split.

This is the SINGLE SOURCE OF TRUTH for how a task's data is split. Both sides of
the eval call `make_split()`:

  - the fetch gate (tools/fetch_split.py) writes the TRAIN frame and the
    label-stripped TEST FEATURES into the agent's workdir, and stashes the TEST
    LABELS in a harness-only directory the agent never sees; and
  - the scorer (eval/score_numeric.py) reads those stashed labels back.

Because one function produces all three pieces from one `train_test_split` call,
the agent's i-th prediction lines up with the scorer's i-th label by construction
— no two copies of the split logic to drift out of sync.

This module is trusted harness, NOT the mutation surface. The optimization loop
must not edit it — that would be scoring against a moving target.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".kaggle_cache"  # raw downloaded CSVs, reused across rounds

TEST_SIZE = 0.25  # held-out fraction; pinned so splits are reproducible


@dataclass
class Split:
    """One task's data, split once. test_features has the target column REMOVED."""

    train: pd.DataFrame          # features + target — the agent trains on this
    test_features: pd.DataFrame  # features only, target stripped — agent predicts on this
    test_labels: pd.Series       # the held-out truth — harness-only, never given to agent
    target: str


def _download_slug(slug: str) -> Path:
    """Download a Kaggle dataset by slug into the cache; return its directory.

    Cached: the first call pays the download, later calls reuse the files. The
    benchmark can still drift if the dataset OWNER changes the upload between
    cache clears — the accepted cost of a live-fetch eval (see README).
    """
    dest = CACHE_DIR / slug.replace("/", "__")
    if dest.exists() and any(dest.glob("*.csv")):
        return dest
    dest.mkdir(parents=True, exist_ok=True)

    # Import lazily so importing this module doesn't require Kaggle creds.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(slug, path=str(dest), unzip=True)

    # Some SDK versions leave a .zip instead of unzipping; handle both.
    if not any(dest.glob("*.csv")):
        for zp in dest.glob("*.zip"):
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(dest)
    return dest


def _load_single_csv(directory: Path) -> pd.DataFrame:
    """Load the dataset's main CSV. Most classic datasets ship exactly one."""
    csvs = sorted(directory.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"no CSV in downloaded dataset at {directory}")
    # If multiple, pick the largest — the main table, not a sample/submission.
    main = max(csvs, key=lambda p: p.stat().st_size)
    return pd.read_csv(main)


def make_split(slug: str, target: str, split_seed: int) -> Split:
    """Download `slug` and split it once into train / test_features / test_labels.

    Splits the RAW rows with train_test_split(test_size=TEST_SIZE,
    random_state=split_seed), then drops the target column from the test features
    so the agent literally cannot copy the held-out labels. Indexes are reset so
    row order is positional and identical on both sides (gate and scorer).
    """
    from sklearn.model_selection import train_test_split

    df = _load_single_csv(_download_slug(slug))
    if target not in df.columns:
        raise KeyError(
            f"target column {target!r} not in dataset {slug!r}; "
            f"columns are {list(df.columns)}"
        )

    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=split_seed)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return Split(
        train=train_df,
        test_features=test_df.drop(columns=[target]),
        test_labels=test_df[target],
        target=target,
    )


def dataset_columns(slug: str) -> list[str]:
    """Column names of a dataset — used by the probe to verify target columns."""
    return list(_load_single_csv(_download_slug(slug)).columns)

"""Shared data loading, labels, tabular encoding and the Problem 2 metric.

Everything that both the masking/feature scripts and the classifier script
need lives here so they agree on ordering, labels and folds.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"

POSITIVE = ["BCC", "MEL", "SCC", "ACK"]   # cancerous -> 1
NEGATIVE = ["NEV", "SEK"]                 # benign    -> 0
BINARY_COLS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]

# Problem 2 metric groups: Young (<30), Adult (30-60), Senior (60+)
AGE_BINS = [-np.inf, 30, 60, np.inf]
AGE_LABELS = ["young", "adult", "senior"]

SPLITS = {
    "train": ("x_train_img.npz", "x_train.csv"),
    "test": ("x_test_img.npz", "x_test.csv"),
}


def load_images(split):
    """(N, 256, 256, 3) uint8 images and their ids, checked against the CSV order."""
    img_file, csv_file = SPLITS[split]
    with np.load(ROOT / img_file, allow_pickle=True) as d:
        imgs, ids = d["images"], d["image_ids"]
    meta = pd.read_csv(ROOT / csv_file)
    assert np.all(ids == meta["img_id"].to_numpy()), f"{split}: image ids != {csv_file} order"
    return imgs, ids


def load_meta(split):
    return pd.read_csv(ROOT / SPLITS[split][1])


def load_labels():
    """Binary cancer label (1 = BCC/MEL/SCC/ACK) aligned with x_train.csv."""
    y = pd.read_csv(ROOT / "y_train.csv")
    meta = load_meta("train")
    assert (y["img_id"] == meta["img_id"]).all()
    assert set(y["fine_label"]) <= set(POSITIVE + NEGATIVE)
    return y["fine_label"].isin(POSITIVE).astype(int).to_numpy()


def age_groups(meta):
    """Integer age group per row (0 young, 1 adult, 2 senior), right-open bins."""
    return pd.cut(meta["age"], AGE_BINS, right=False, labels=False).astype(int).to_numpy()


def encode_tabular(train_meta, other_meta=None):
    """Age, the 6 yes/no answers and a one-hot of region, fit on train only.

    Returns (train_df, other_df) with identical columns; other_df is None if
    other_meta is None.
    """
    regions = sorted(train_meta["region"].unique())

    def enc(m):
        out = pd.DataFrame(index=m.index)
        out["age"] = m["age"].astype(float)
        for c in BINARY_COLS:
            out[c] = m[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
        for r in regions:
            out[f"region_{r}"] = (m["region"] == r).astype(float)
        return out.fillna(0.0)

    return enc(train_meta), (enc(other_meta) if other_meta is not None else None)


def safe_auroc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def group_aurocs(y, p, groups):
    """AUROC within each age group (NaN when a group lacks one of the classes)."""
    return {name: safe_auroc(y[groups == g], p[groups == g]) for g, name in enumerate(AGE_LABELS)}


def min_group_auroc(y, p, groups):
    """The leaderboard metric: worst AUROC across the three age groups."""
    vals = list(group_aurocs(y, p, groups).values())
    return np.nan if any(np.isnan(v) for v in vals) else float(min(vals))

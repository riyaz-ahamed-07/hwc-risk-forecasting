"""Temporal split with a gap, plus a geographic hold-out of whole cells."""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_splits(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add a `split` column.

    Calendar weeks are cut once for every cell: train, then `gap_weeks` unused
    weeks, then validation, then `gap_weeks` unused weeks, then test.
    A fraction of cell ids is held out of train/val entirely and scored only on
    the test weeks (`test_geographic`). Remaining cells on the test weeks are
    `test_temporal`.
    """
    out = df.copy()
    out["week_start"] = pd.to_datetime(out["week_start"])
    weeks = list(pd.DatetimeIndex(sorted(out["week_start"].unique())))
    n = len(weeks)
    gap = int(cfg["window"]["gap_weeks"])
    if gap < 1:
        raise ValueError("window.gap_weeks must be >= 1")
    n_test = max(1, int(round(n * float(cfg["split"]["test_fraction"]))))
    n_val = max(1, int(round(n * float(cfg["split"]["val_fraction"]))))
    if n_test + n_val + 2 * gap >= n:
        raise ValueError(
            f"Not enough weeks ({n}) for test={n_test}, val={n_val}, gap={gap}"
        )
    val_end = n - n_test - gap
    val_start = val_end - n_val
    train_end = val_start - gap
    if train_end <= 0:
        raise ValueError("temporal split produced an empty train period")
    train_weeks = set(weeks[:train_end])
    val_weeks = set(weeks[val_start:val_end])
    test_weeks = set(weeks[-n_test:])

    cells = np.array(sorted(out["cell_id"].astype(str).unique()))
    geo_fraction = float(cfg["split"]["geo_holdout_fraction"])
    if geo_fraction <= 0 or len(cells) < 2:
        hold: set[str] = set()
    else:
        rng = np.random.default_rng(int(cfg["seed"]))
        rng.shuffle(cells)
        n_hold = int(round(len(cells) * geo_fraction))
        n_hold = min(max(n_hold, 1), len(cells) - 1)
        hold = set(cells[:n_hold].tolist())

    splits = []
    for cell, week in zip(out["cell_id"].astype(str), out["week_start"]):
        if week in test_weeks and cell in hold:
            splits.append("test_geographic")
        elif week in test_weeks and cell not in hold:
            splits.append("test_temporal")
        elif week in val_weeks and cell not in hold:
            splits.append("val")
        elif week in train_weeks and cell not in hold:
            splits.append("train")
        else:
            splits.append("unused")
    out["split"] = splits
    # Stash the cut so tests and the manifest can check the gap without refitting.
    out.attrs["train_week_max"] = str(pd.Timestamp(max(train_weeks)).date())
    out.attrs["val_week_min"] = str(pd.Timestamp(min(val_weeks)).date())
    out.attrs["val_week_max"] = str(pd.Timestamp(max(val_weeks)).date())
    out.attrs["test_week_min"] = str(pd.Timestamp(min(test_weeks)).date())
    out.attrs["holdout_cells"] = sorted(hold)
    return out

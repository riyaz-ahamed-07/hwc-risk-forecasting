"""Temporal split with a gap, and a geographic hold-out that drops neighbour cells."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.halo.simulator_v2 import grid_neighbors


def temporal_blocks(weeks: list, test_fraction: float = 0.2, val_fraction: float = 0.1, calib_fraction: float = 0.1, gap: int = 4) -> dict[str, set]:
    weeks = list(pd.to_datetime(pd.Series(weeks)).sort_values().unique())
    n = len(weeks)
    n_test = max(4, int(round(n * test_fraction)))
    n_val = max(4, int(round(n * val_fraction)))
    n_cal = max(4, int(round(n * calib_fraction)))
    if n_test + n_val + n_cal + 3 * gap >= n:
        gap = 1
    test = set(weeks[-n_test:])
    cal_end = n - n_test - gap
    cal_start = cal_end - n_cal
    val_end = cal_start - gap
    val_start = val_end - n_val
    train_end = val_start - gap
    if min(cal_start, val_start, train_end) <= 0:
        raise ValueError(f"Not enough weeks ({n}) for gapped temporal blocks")
    return {
        "train": set(weeks[:train_end]),
        "val": set(weeks[val_start:val_end]),
        "calib": set(weeks[cal_start:cal_end]),
        "test": test,
    }


def assign_temporal(df: pd.DataFrame, gap: int = 4) -> pd.DataFrame:
    out = df.copy()
    out["week_start"] = pd.to_datetime(out["week_start"])
    blocks = temporal_blocks(list(out["week_start"].unique()), gap=gap)
    week_to_split = {}
    for name, weeks in blocks.items():
        for week in weeks:
            week_to_split[pd.Timestamp(week)] = name

    def label(week):
        return week_to_split.get(pd.Timestamp(week), "unused")

    out["split"] = [label(w) for w in out["week_start"]]
    return out


def assign_geographic(df: pd.DataFrame, fraction: float = 0.2, seed: int = 42, buffer: bool = True) -> pd.DataFrame:
    """Hold out whole cells. Neighbours of held-out cells are unused, not trained."""
    out = df.copy()
    cells = np.array(sorted(out["cell_id"].astype(str).unique()))
    if len(cells) < 4:
        out["geo_split"] = "train"
        return out
    rng = np.random.default_rng(seed)
    rng.shuffle(cells)
    n_hold = min(max(1, int(round(len(cells) * fraction))), len(cells) - 2)
    hold = set(cells[:n_hold].tolist())
    neighbors = grid_neighbors(list(cells))
    buffered = set()
    if buffer:
        for cell in hold:
            buffered.update(neighbors.get(cell, []))
        buffered -= hold
    train_cells = set(cells.tolist()) - hold - buffered

    def tag(cell: str) -> str:
        if cell in hold:
            return "test_geographic"
        if cell in buffered:
            return "buffer"
        if cell in train_cells:
            return "train_geographic"
        return "unused"

    out["geo_split"] = [tag(str(c)) for c in out["cell_id"]]
    return out

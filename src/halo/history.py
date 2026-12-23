"""Leakage-safe multi-week history built only from labels before week t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import _weeks_since_positive

RICH_HISTORY_COLS = [
    "hist_y_lag2",
    "hist_y_lag3",
    "hist_y_roll8",
    "hist_y_roll26",
    "hist_weeks_since",
]


def attach_rich_history(frame: pd.DataFrame, cap: int = 52) -> pd.DataFrame:
    """Add longer reported-label history. Current-week y is never used."""
    if "y" not in frame.columns or "cell_id" not in frame.columns:
        return frame
    out = frame.copy()
    out["_order"] = np.arange(len(out))
    pieces = []
    for _, sub in out.groupby("cell_id", sort=False):
        sub = sub.sort_values("week_start").copy()
        y = sub["y"].astype(float)
        sub["hist_y_lag2"] = y.shift(2)
        sub["hist_y_lag3"] = y.shift(3)
        sub["hist_y_roll8"] = y.shift(1).rolling(8, min_periods=4).mean()
        sub["hist_y_roll26"] = y.shift(1).rolling(26, min_periods=8).mean()
        sub["hist_weeks_since"] = _weeks_since_positive(y.to_numpy(dtype=float), cap)
        pieces.append(sub)
    built = pd.concat(pieces, ignore_index=True).sort_values("_order")
    built = built.drop(columns=["_order"]).reset_index(drop=True)
    return built

"""Rank cell-weeks by risk and measure a fixed review budget."""

from __future__ import annotations

import numpy as np


def precision_recall_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
    positive_total: int | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    k_eff = min(int(k), len(y_true))
    if k_eff <= 0:
        return {"k": 0, "precision_at_k": float("nan"), "recall_at_k": float("nan"), "hits": 0}
    order = np.argsort(-scores, kind="mergesort")[:k_eff]
    hits = int(y_true[order].sum())
    total = int(y_true.sum()) if positive_total is None else int(positive_total)
    precision = hits / k_eff
    recall = hits / total if total else float("nan")
    return {"k": k_eff, "precision_at_k": float(precision), "recall_at_k": float(recall), "hits": hits}


def uncertainty_flag(uncertainty: np.ndarray, quantile: float) -> np.ndarray:
    """Flag the upper tail of a review queue. The cut is not fit on labels."""
    uncertainty = np.asarray(uncertainty, dtype=float)
    if len(uncertainty) == 0:
        return np.array([], dtype=bool)
    cut = float(np.quantile(uncertainty, quantile))
    return uncertainty >= cut

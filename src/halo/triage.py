"""Budgeted alert / verify / no-alert triage with conformal risk control."""

from __future__ import annotations

import numpy as np


def miss_rate(y: np.ndarray, no_action: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    return float(((y == 1) & no_action).sum() / positives)


def choose_tau(y_cal: np.ndarray, scores_cal: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
    """Largest tau with weighted miss rate of {score < tau} at most alpha.

    Larger tau sends more cells to no-alert, so the miss rate rises. The search
    keeps the miss rate on the calibration scores at or below alpha.
    """
    y = np.asarray(y_cal).astype(int)
    scores = np.asarray(scores_cal, dtype=float)
    if weights is None:
        weights = np.ones(len(y))
    weights = np.asarray(weights, dtype=float)
    if y.sum() == 0:
        return 0.0
    candidates = np.unique(np.concatenate([scores, [0.0, 1.0]]))
    best = 0.0
    for tau in candidates:
        no_action = scores < tau
        pos = (y == 1)
        denom = float(weights[pos].sum())
        if denom <= 0:
            continue
        rate = float(weights[pos & no_action].sum() / denom)
        if rate <= alpha + 1e-12:
            best = float(tau)
    return best


def triage(
    scores: np.ndarray,
    uncertainty: np.ndarray,
    tau: float,
    k: int,
    uncertainty_quantile: float = 0.9,
) -> dict[str, np.ndarray]:
    """Dispatch the top k, no-alert below tau, and send the rest plus uncertain rows to verify."""
    scores = np.asarray(scores, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    n = len(scores)
    dispatch = np.zeros(n, dtype=bool)
    if n and k > 0:
        order = np.argsort(-scores, kind="mergesort")[: min(k, n)]
        dispatch[order] = True
    no_alert = (scores < tau) & ~dispatch
    if len(uncertainty):
        cut = float(np.quantile(uncertainty, uncertainty_quantile))
        uncertain = uncertainty >= cut
    else:
        uncertain = np.zeros(n, dtype=bool)
    verify = ~dispatch & ~no_alert
    verify = verify | (uncertain & ~dispatch)
    no_alert = no_alert & ~verify
    return {"dispatch": dispatch, "verify": verify, "no_alert": no_alert}

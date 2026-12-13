"""Model-agnostic calibration and alert / verify / no-alert triage.

Any score vector can be passed in. Temperature or isotonic calibration is fit
on a calibration block only. The no-alert threshold uses conformal risk control
with the finite-sample ``+1`` correction, then adaptive conformal updates
week by week so a later time block is not stuck with an earlier threshold.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def miss_rate(y: np.ndarray, no_action: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    return float(((y == 1) & np.asarray(no_action).astype(bool)).sum() / positives)


def _weights(weights: np.ndarray | None, n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n, dtype=float)
    out = np.asarray(weights, dtype=float)
    if len(out) != n:
        raise ValueError("weights must match the scores")
    return np.clip(out, 1e-6, None)


def upper_miss_rate(y: np.ndarray, scores: np.ndarray, tau: float, weights: np.ndarray | None = None) -> float:
    """Finite-sample upper bound (1 + weighted misses) / (weighted positives + 1)."""
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    w = _weights(weights, len(y))
    pos = y == 1
    missed = pos & (scores < tau)
    return float((1.0 + w[missed].sum()) / (w[pos].sum() + 1.0))


def legacy_empirical_tau(y_cal: np.ndarray, scores_cal: np.ndarray, alpha: float) -> float:
    """The previous rule: largest tau whose raw miss rate on the calibration rows is at most alpha.

    Kept so a run can compare that single frozen threshold with the finite-sample bound.
    """
    y = np.asarray(y_cal).astype(int)
    scores = np.asarray(scores_cal, dtype=float)
    if len(y) == 0 or int(y.sum()) == 0:
        return 0.0
    candidates = np.unique(np.concatenate([scores, np.array([0.0, 1.0])]))
    best = 0.0
    for tau in candidates:
        rate = miss_rate(y, scores < float(tau))
        if np.isfinite(rate) and rate <= alpha + 1e-12:
            best = float(tau)
    return best


def choose_tau(y_cal: np.ndarray, scores_cal: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
    """Largest tau whose finite-sample miss-rate bound is at most alpha.

    ``scores < tau`` is no-alert. A larger tau declares more no-alerts and can
    only raise the miss rate, so the search keeps the conservative bound on
    the calibration scores at or below alpha.
    """
    y = np.asarray(y_cal).astype(int)
    scores = np.asarray(scores_cal, dtype=float)
    if len(y) == 0 or int(y.sum()) == 0:
        return 0.0
    candidates = np.unique(np.concatenate([scores, np.array([0.0, 1.0])]))
    best = 0.0
    for tau in candidates:
        if upper_miss_rate(y, scores, float(tau), weights) <= alpha + 1e-12:
            best = float(tau)
    return best


def calibrate_scores(
    scores: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    select_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Fit temperature and isotonic maps on ``fit_mask``. Pick the one with lower Brier on ``select_mask``.

    When no selection mask is given, temperature scaling is used. Isotonic is
    skipped when the fit block has fewer than 8 positives.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    fit_mask = np.asarray(fit_mask).astype(bool)
    if int(fit_mask.sum()) < 5 or len(np.unique(y[fit_mask])) < 2:
        return np.clip(scores, 1e-6, 1 - 1e-6), "identity"

    def brier(pred: np.ndarray, mask: np.ndarray) -> float:
        return float(np.mean((pred[mask] - y[mask]) ** 2))

    logits = np.log(np.clip(scores[fit_mask], 1e-6, 1 - 1e-6) / np.clip(1 - scores[fit_mask], 1e-6, 1 - 1e-6))

    def temperature_apply(temperature: float) -> np.ndarray:
        z = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / np.clip(1 - scores, 1e-6, 1 - 1e-6))
        return 1.0 / (1.0 + np.exp(-z / temperature))

    grid = np.linspace(0.05, 5.0, 40)
    temperature = float(grid[int(np.argmin([brier(temperature_apply(t), fit_mask) for t in grid]))])
    # One-dimensional refinement around the grid point.
    local = np.linspace(max(0.05, temperature - 0.2), temperature + 0.2, 21)
    temperature = float(local[int(np.argmin([brier(temperature_apply(t), fit_mask) for t in local]))])
    temp_scores = temperature_apply(temperature)
    chosen = "temperature"
    chosen_scores = temp_scores
    if select_mask is not None and int(np.asarray(select_mask).sum()) >= 5 and y[fit_mask].sum() >= 8:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
        iso.fit(scores[fit_mask], y[fit_mask])
        iso_scores = iso.predict(scores)
        select = np.asarray(select_mask).astype(bool)
        if brier(iso_scores, select) + 1e-12 < brier(temp_scores, select):
            chosen = "isotonic"
            chosen_scores = iso_scores
    return np.clip(chosen_scores, 1e-6, 1 - 1e-6), chosen


def fit_reporting_propensity(
    distance: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    distance_new: np.ndarray,
) -> np.ndarray | None:
    """P(reported | latent event, distance), fit only on calibration rows where z is 1.

    Returns None when latent events are unavailable. Real tracks therefore keep
    triage on reported labels.
    """
    z = np.asarray(z)
    if np.isnan(z).all():
        return None
    known = np.isfinite(z)
    mask = known & (np.asarray(z).astype(float) == 1)
    if int(mask.sum()) < 8 or len(np.unique(np.asarray(y)[mask])) < 2:
        rate = float(np.asarray(y)[mask].mean()) if mask.any() else 1.0
        return np.full(len(distance_new), np.clip(rate, 0.05, 1.0))
    model = LogisticRegression(max_iter=200, solver="lbfgs")
    model.fit(np.asarray(distance, dtype=float)[mask].reshape(-1, 1), np.asarray(y).astype(int)[mask])
    rho = model.predict_proba(np.asarray(distance_new, dtype=float).reshape(-1, 1))[:, 1]
    return np.clip(rho, 0.05, 1.0)


def latent_scores(reported_scores: np.ndarray, rho: np.ndarray | None) -> np.ndarray | None:
    if rho is None:
        return None
    return np.clip(np.asarray(reported_scores, dtype=float) / np.asarray(rho, dtype=float), 1e-6, 1 - 1e-6)


def domain_weights(x_source: np.ndarray, x_target: np.ndarray, x_weight: np.ndarray) -> np.ndarray:
    """Importance weights p(target)/p(source) from a domain classifier. Clipped."""
    x_s = np.asarray(x_source, dtype=float)
    x_t = np.asarray(x_target, dtype=float)
    if len(x_s) < 5 or len(x_t) < 5:
        return np.ones(len(x_weight))
    x = np.vstack([x_s, x_t])
    y = np.concatenate([np.zeros(len(x_s)), np.ones(len(x_t))])
    model = LogisticRegression(max_iter=200, solver="lbfgs")
    model.fit(x, y)
    prob = model.predict_proba(np.asarray(x_weight, dtype=float))[:, 1]
    source = np.clip(1.0 - prob, 1e-3, 1.0)
    return np.clip(prob / source, 0.25, 4.0)


def triage(
    scores: np.ndarray,
    uncertainty: np.ndarray,
    tau: float,
    k: int,
    uncertainty_quantile: float = 0.9,
) -> dict[str, np.ndarray]:
    """Dispatch the top k, no-alert below tau, and send the rest plus uncertain rows to verify.

    Uncertain rows are moved from no-alert to verify only after tau is applied.
    That move cannot increase the miss rate.
    """
    scores = np.asarray(scores, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    n = len(scores)
    dispatch = np.zeros(n, dtype=bool)
    if n and k > 0:
        order = np.argsort(-scores, kind="mergesort")[: min(int(k), n)]
        dispatch[order] = True
    no_alert = (scores < tau) & ~dispatch
    # A constant uncertainty (including the all-zero default) has no top quantile.
    # Treating every row as uncertain would delete the no-alert set and force the miss rate to zero.
    uncertain = np.zeros(n, dtype=bool)
    if len(uncertainty) and float(np.nanmax(uncertainty) - np.nanmin(uncertainty)) > 0:
        cut = float(np.quantile(uncertainty, uncertainty_quantile))
        uncertain = uncertainty >= cut
    verify = (~dispatch & ~no_alert) | (uncertain & ~dispatch)
    no_alert = no_alert & ~verify
    return {"dispatch": dispatch, "verify": verify, "no_alert": no_alert}


def adaptive_decisions(
    scores: np.ndarray,
    y: np.ndarray,
    weeks: np.ndarray,
    calib_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    alpha: float = 0.1,
    k: int = 10,
    gamma: float = 0.05,
    window: int = 26,
    weights: np.ndarray | None = None,
    uncertainty: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Walk test weeks in time. Tau is refit each week and alpha is updated with ACI.

    Past test weeks are appended to the calibration window only after that week
    has been scored, which is the online adaptive-conformal protocol.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    weeks = np.asarray(weeks)
    calib_mask = np.asarray(calib_mask).astype(bool)
    test_mask = np.asarray(test_mask).astype(bool)
    uncertainty = np.zeros(len(scores)) if uncertainty is None else np.asarray(uncertainty, dtype=float)
    n = len(scores)
    dispatch = np.zeros(n, dtype=bool)
    verify = np.zeros(n, dtype=bool)
    no_alert = np.zeros(n, dtype=bool)
    tau_used = np.full(n, np.nan)
    alpha_level = float(alpha)
    order = sorted(list(dict.fromkeys(weeks[test_mask])), key=lambda w: str(w))
    calib_idx = list(np.where(calib_mask)[0])
    recent: list[int] = []
    recent_weeks = 0
    weekly_miss = []
    for week in order:
        rows = np.where(test_mask & (weeks == week))[0]
        if len(rows) == 0:
            continue
        # After eight scored weeks and 20 reported positives, drop the original
        # calibration block. Leaving it in forever keeps tau stuck on the
        # pre-shift scores, which is how a 0.10 calibration target became a
        # 0.136 test miss.
        recent_pos = int(y[recent].sum()) if recent else 0
        if recent_weeks >= 8 and recent_pos >= 20:
            hist = np.array(recent, dtype=int)
        else:
            hist = np.array(calib_idx + recent, dtype=int)
        tau = choose_tau(y[hist], scores[hist], alpha_level, None if weights is None else weights[hist])
        decision = triage(scores[rows], uncertainty[rows], tau=tau, k=k)
        dispatch[rows] = decision["dispatch"]
        verify[rows] = decision["verify"]
        no_alert[rows] = decision["no_alert"]
        tau_used[rows] = tau
        week_rate = miss_rate(y[rows], no_alert[rows])
        if np.isfinite(week_rate):
            weekly_miss.append(week_rate)
            alpha_level = float(np.clip(alpha_level + gamma * (alpha - week_rate), 0.01, 0.5))
        recent.extend(rows.tolist())
        recent_weeks += 1
        if window > 0 and recent_weeks > window:
            # Drop whole weeks from the front until the window length is met.
            # `recent` is appended in week order, so the cut is the oldest week boundary.
            overflow = recent_weeks - window
            # Each week may have a different row count; peel weeks from the front.
            peeled = 0
            cursor = 0
            seen = None
            for idx in recent:
                wk = weeks[idx]
                if seen is None:
                    seen = wk
                if wk != seen:
                    peeled += 1
                    seen = wk
                    if peeled >= overflow:
                        break
                cursor += 1
            recent = recent[cursor:]
            recent_weeks = len(dict.fromkeys(weeks[i] for i in recent))
    return {
        "dispatch": dispatch,
        "verify": verify,
        "no_alert": no_alert,
        "tau": tau_used,
        "weekly_miss": np.asarray(weekly_miss, dtype=float),
        "alpha_final": alpha_level,
    }


def run_triage(
    scores: np.ndarray,
    y: np.ndarray,
    weeks: np.ndarray,
    calib_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    alpha: float = 0.1,
    k: int = 10,
    gamma: float = 0.05,
    uncertainty: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    y_latent: np.ndarray | None = None,
    rho: np.ndarray | None = None,
    distance: np.ndarray | None = None,
    z_for_rho: np.ndarray | None = None,
) -> dict:
    """Calibrate scores, optionally correct for under-reporting, then run adaptive triage.

    This is the single entry point for logistic regression, trees, persistence, and HALO-Net.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    calib_mask = np.asarray(calib_mask).astype(bool)
    # Hold out the last 30% of calibration weeks to choose temperature vs isotonic.
    calib_weeks = list(dict.fromkeys(np.asarray(weeks)[calib_mask]))
    calib_weeks = sorted(calib_weeks, key=lambda w: str(w))
    cut = max(1, int(round(len(calib_weeks) * 0.7)))
    fit_weeks = set(map(str, calib_weeks[:cut]))
    sel_weeks = set(map(str, calib_weeks[cut:]))
    week_s = np.asarray([str(w) for w in weeks])
    fit_mask = calib_mask & np.isin(week_s, list(fit_weeks))
    sel_mask = calib_mask & np.isin(week_s, list(sel_weeks)) if sel_weeks else None
    calibrated, method = calibrate_scores(scores, y, fit_mask if fit_mask.any() else calib_mask, sel_mask)
    rho_hat = rho
    if rho_hat is None and distance is not None and z_for_rho is not None:
        rho_hat = fit_reporting_propensity(np.asarray(distance)[calib_mask], y[calib_mask], np.asarray(z_for_rho)[calib_mask], distance)
    latent = latent_scores(calibrated, rho_hat) if rho_hat is not None else None
    # Rank alerts by latent risk when the simulator tells us rho. Otherwise use calibrated reported risk.
    rank_scores = latent if latent is not None else calibrated
    eval_y = np.asarray(y_latent).astype(int) if y_latent is not None else y
    # Thresholds are fit on reported outcomes only. Latent labels are used afterwards, for evaluation.
    static_tau = choose_tau(y[calib_mask], rank_scores[calib_mask], alpha, None if weights is None else np.asarray(weights)[calib_mask])
    static = triage(
        rank_scores[test_mask],
        np.zeros(int(test_mask.sum())) if uncertainty is None else np.asarray(uncertainty)[test_mask],
        tau=static_tau,
        k=k,
    )
    adaptive = adaptive_decisions(
        rank_scores,
        y,
        weeks,
        calib_mask,
        test_mask,
        alpha=alpha,
        k=k,
        gamma=gamma,
        uncertainty=uncertainty,
        weights=weights,
    )
    test = np.asarray(test_mask).astype(bool)
    latent_miss = float("nan")
    if y_latent is not None and np.isfinite(np.asarray(y_latent, dtype=float)[test]).all():
        latent_miss = miss_rate(np.asarray(y_latent).astype(int)[test], adaptive["no_alert"][test])
    return {
        "calibration": method,
        "scores": calibrated,
        "rho": rho_hat,
        "rank_scores": rank_scores,
        "static_tau": static_tau,
        "static_miss_rate": miss_rate(y[test], static["no_alert"]),
        "static_latent_miss_rate": miss_rate(np.asarray(y_latent).astype(int)[test], static["no_alert"]) if y_latent is not None else float("nan"),
        "adaptive_miss_rate": miss_rate(y[test], adaptive["no_alert"][test]),
        "latent_miss_rate": latent_miss,
        "verify_fraction": float(adaptive["verify"][test].mean()) if test.any() else float("nan"),
        "no_alert_fraction": float(adaptive["no_alert"][test].mean()) if test.any() else float("nan"),
        "dispatch_precision": float(eval_y[test][adaptive["dispatch"][test]].mean()) if test.any() and adaptive["dispatch"][test].any() else float("nan"),
        "weekly_miss": adaptive["weekly_miss"],
        "decisions": adaptive,
        "evaluated_against": "z_true" if y_latent is not None else "y_reported",
    }

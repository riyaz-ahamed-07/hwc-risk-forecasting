"""HALO-Net v2 unit tests. They do not run the full HWC-Shift benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.halo.benchmark import TREE_COLS, _prepare_frame
from src.halo.history import RICH_HISTORY_COLS, attach_rich_history
from src.halo.model_v2 import HaloNetV2
from src.halo.train_v2 import choose_gate, fit_halo_v2


def _toy_frame(n_cells: int = 4, n_weeks: int = 36) -> pd.DataFrame:
    rows = []
    weeks = pd.date_range("2020-01-06", periods=n_weeks, freq="7D")
    rng = np.random.default_rng(0)
    for i in range(n_cells):
        y_hist = 0
        for t, week in enumerate(weeks):
            y = int((i + t) % 5 == 0)
            rows.append(
                {
                    "cell_id": f"c0{i}_00",
                    "week_start": week,
                    "rain_lag1": float(rng.normal()),
                    "t2m_lag1": 24.0 + i,
                    "rh_lag1": 70.0,
                    "rain_roll8": 10.0,
                    "rain_roll26": 12.0,
                    "t2m_roll26": 24.0,
                    "week_sin": 0.1,
                    "week_cos": 0.2,
                    "hist_y_lag1": float(y_hist),
                    "hist_y_roll4": 0.25,
                    "hist_y_roll12": 0.2,
                    "hist_y_decay": 0.1 * y_hist,
                    "nbr_hist_decay": 0.05,
                    "sp_lat": 10.0 + i,
                    "sp_lon": 76.0,
                    "sp_elevation_m": 500.0,
                    "wildlife_observed": 0.0,
                    "wildlife_effort": np.nan,
                    "sp_dist_populated_km": 5.0 + 10 * i,
                    "y": y,
                    "split": "train" if t < 24 else ("monitor" if t < 28 else ("val" if t < 32 else "test")),
                }
            )
            y_hist = y
    return pd.DataFrame(rows)


def test_rich_history_does_not_use_the_current_label():
    frame = _toy_frame()
    base = attach_rich_history(frame)
    changed = frame.copy()
    last = changed.index[-1]
    changed.loc[last, "y"] = 1 - int(changed.loc[last, "y"])
    after = attach_rich_history(changed)
    for col in RICH_HISTORY_COLS:
        assert float(base.loc[last, col]) == float(after.loc[last, col]) or (
            pd.isna(base.loc[last, col]) and pd.isna(after.loc[last, col])
        )


def test_prepare_frame_gives_the_risk_features_the_reporting_covariate():
    prepared = _prepare_frame(_toy_frame())
    for col in TREE_COLS:
        assert col in prepared.columns
    assert "sp_dist_populated_km" in TREE_COLS
    assert "hist_y_roll26" in TREE_COLS


def test_v2_residual_starts_at_the_anchor_logit():
    torch.manual_seed(0)
    model = HaloNetV2(n_features=6, d_model=8, dropout=0.0, use_stpp=True)
    model.eval()
    features = torch.randn(5, 6)
    anchor = torch.linspace(-1.0, 1.0, 5)
    hist = torch.rand(5)
    with torch.no_grad():
        logit = model(features, anchor, hist, hist)
        residual = model.residual_logit(features, hist, hist)
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-6)
    assert torch.allclose(logit, anchor, atol=1e-6)


def test_reporting_covariate_can_change_v2_features():
    prepared = _prepare_frame(_toy_frame())
    assert prepared["sp_dist_populated_km"].nunique() > 1


def test_gate_stays_off_when_the_residual_hurts_monitor_auc():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    anchor = np.array([-2.0, -1.5, 1.5, 2.0, -1.0, 1.0, -0.5, 0.8])
    residual = -anchor * 3.0
    monitor = np.ones(len(y), dtype=bool)
    gate = choose_gate(anchor, residual, y, monitor)
    assert gate == 0.0


def test_fit_halo_v2_does_not_need_test_labels_for_the_gate():
    frame = _prepare_frame(_toy_frame())
    pred = fit_halo_v2(
        frame,
        epochs=3,
        patience=2,
        lr=0.01,
        seed=0,
        d_model=16,
        members=1,
        batch_size=32,
        lgb_params={"n_estimators": 20, "num_leaves": 8},
    )
    assert pred["gate"] in {0.0, 0.25, 0.5, 0.75, 1.0}
    assert pred["psi"].shape == (len(frame),)
    assert np.all((pred["psi"] > 0) & (pred["psi"] < 1))
    # Scramble test labels after the fact: the fitted scores stay the scores
    # that were produced without reading those labels for selection.
    scrambled = frame.copy()
    scrambled.loc[scrambled["split"] == "test", "y"] = 1 - scrambled.loc[scrambled["split"] == "test", "y"]
    pred_again = fit_halo_v2(
        scrambled,
        epochs=3,
        patience=2,
        lr=0.01,
        seed=0,
        d_model=16,
        members=1,
        batch_size=32,
        lgb_params={"n_estimators": 20, "num_leaves": 8},
    )
    train_monitor = frame["split"].isin(["train", "monitor"]).to_numpy()
    assert np.allclose(pred["psi"][train_monitor], pred_again["psi"][train_monitor], atol=1e-5)

"""Leakage, calibration, ranking, and label-interface tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.features import assemble_supervised_table
from src.data.grid import GridSpec
from src.data.labels import RealIncidentLabelSource, SimulatedLabelSource, load_label_source
from src.data.splits import assign_splits
from src.evaluation.alerts import precision_recall_at_k
from src.evaluation.calibration import expected_calibration_error, fit_temperature, sigmoid
from src.evaluation.metrics import negative_log_likelihood
from src.models.forecaster import HWCRiskForecaster
from src.models.mlp import SingleModalityMLP
from src.preprocessing.pipeline import FeatureScaler, MedianImputer
from src.training.loop import fit_torch_model
from src.training.train import configured_epochs


def _weekly(counts: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    weeks = pd.date_range("2020-01-06", periods=len(counts), freq="7D")
    weekly = pd.DataFrame(
        {
            "cell_id": ["c00_00"] * len(counts),
            "week_start": weeks,
            "n_elephant": counts,
            "n_leopard": np.zeros(len(counts)),
            "n_tiger": np.zeros(len(counts)),
            "n_boar": np.zeros(len(counts)),
            "t2m_mean": np.linspace(20, 28, len(counts)),
            "rain_sum": np.linspace(0, 40, len(counts)),
            "rh_mean": np.full(len(counts), 70.0),
            "ws_mean": np.full(len(counts), 1.5),
        }
    )
    static = pd.DataFrame(
        {
            "cell_id": ["c00_00"],
            "sp_lat": [11.0],
            "sp_lon": [76.0],
            "sp_elevation_m": [900.0],
            "sp_dist_populated_km": [12.0],
        }
    )
    return weekly, static


def _simulator() -> SimulatedLabelSource:
    return SimulatedLabelSource(
        {
            "seed": 7,
            "intercept": -1.5,
            "coef_log_wildlife": 2.0,
            "coef_rainfall_per_50mm": 0.2,
            "coef_monsoon": 0.1,
            "coef_human": 0.4,
            "coef_interaction": 0.5,
            "noise_std": 0.01,
            "human_distance_scale_km": 20,
        }
    )


def test_lag_features_exclude_the_target_week():
    counts = [1, 2, 3, 4, 5, 6, 7]
    weekly, static = _weekly(counts)
    modeling, audit, _schema = assemble_supervised_table(
        weekly, static, _simulator(), lookback_weeks=4, hist_cap_weeks=52
    )
    assert not any(col.startswith("tw_") for col in modeling.columns)
    # First kept week is index 4 (count 5). lag1 is 4; roll4 is 1+2+3+4.
    row = modeling.iloc[0]
    assert row["wl_elephant_lag1"] == 4
    assert row["wl_elephant_roll4"] == 10
    assert audit.iloc[0]["tw_wildlife_count"] == 5


def test_label_changes_when_only_the_target_week_changes():
    low, static = _weekly([0, 0, 0, 0, 0, 0, 0, 0])
    high, _ = _weekly([0, 0, 0, 0, 0, 0, 10, 0])
    model_low, _, _ = assemble_supervised_table(low, static, _simulator(), 4, 52)
    model_high, audit_high, _ = assemble_supervised_table(high, static, _simulator(), 4, 52)
    # Week index 6 is the third supervised row (indices 4,5,6,7 -> rows 0..3).
    feature_cols = [c for c in model_low.columns if c not in {"cell_id", "week_start", "label", "label_is_synthetic"}]
    assert np.allclose(
        model_low.iloc[2][feature_cols].to_numpy(dtype=float),
        model_high.iloc[2][feature_cols].to_numpy(dtype=float),
    )
    assert audit_high.iloc[2]["tw_wildlife_count"] == 10
    _, audit_low, _ = assemble_supervised_table(low, static, _simulator(), 4, 52)
    assert audit_high.iloc[2]["probability"] != audit_low.iloc[2]["probability"]


def test_temporal_gap_and_geographic_disjointness():
    weeks = pd.date_range("2018-01-01", periods=40, freq="7D")
    rows = []
    for cell in ("a", "b", "c", "d"):
        for week in weeks:
            rows.append({"cell_id": cell, "week_start": week, "label": 0})
    frame = pd.DataFrame(rows)
    cfg = {
        "seed": 1,
        "window": {"gap_weeks": 4},
        "split": {"test_fraction": 0.2, "val_fraction": 0.2, "geo_holdout_fraction": 0.25},
    }
    split = assign_splits(frame, cfg)
    train = split.loc[split["split"] == "train", "week_start"]
    val = split.loc[split["split"] == "val", "week_start"]
    test = split.loc[split["split"] == "test_temporal", "week_start"]
    assert train.max() < val.min()
    assert val.max() < test.min()
    assert (val.min() - train.max()).days >= 7 * 4
    assert (test.min() - val.max()).days >= 7 * 4
    train_cells = set(split.loc[split["split"] == "train", "cell_id"])
    geo_cells = set(split.loc[split["split"] == "test_geographic", "cell_id"])
    temporal_cells = set(split.loc[split["split"] == "test_temporal", "cell_id"])
    assert train_cells.isdisjoint(geo_cells)
    assert temporal_cells.isdisjoint(geo_cells)
    assert geo_cells


def test_scaler_and_imputer_use_train_only():
    train = np.array([[0.0], [0.0], [0.0], [4.0]])
    test = np.array([[10.0], [10.0]])
    imputer = MedianImputer().fit(np.array([[1.0], [np.nan], [3.0]]))
    assert imputer.transform(np.array([[np.nan]]))[0, 0] == 2.0
    scaler = FeatureScaler().fit(train)
    transformed = scaler.transform(test)
    assert scaler.mean_[0] == 1.0
    assert not np.allclose(transformed, 0.0)
    pooled = FeatureScaler().fit(np.vstack([train, test]))
    assert pooled.mean_[0] != scaler.mean_[0]


def test_ece_matches_hand_computed_value():
    y = np.array([0.0, 1.0, 1.0, 1.0])
    p = np.array([0.1, 0.1, 0.9, 0.9])
    expected = 0.5 * abs(0.5 - 0.1) + 0.5 * abs(1.0 - 0.9)
    assert abs(expected_calibration_error(y, p, n_bins=2) - expected) < 1e-12


def test_temperature_scaling_reduces_nll_on_miscalibrated_logits():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=4000)
    probability = 1.0 / (1.0 + np.exp(-logits / 3.0))
    y = rng.binomial(1, probability)
    fit, hold = slice(0, 2000), slice(2000, 4000)
    before = negative_log_likelihood(y[hold], sigmoid(logits[hold]))
    temperature = fit_temperature(logits[fit], y[fit])
    after = negative_log_likelihood(y[hold], sigmoid(logits[hold] / temperature))
    assert after < before


def test_alert_ranking_precision_at_k():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.2, 0.9, 0.8, 0.1])
    top2 = precision_recall_at_k(y, scores, 2)
    assert top2["precision_at_k"] == 0.5
    assert top2["recall_at_k"] == 0.5
    top3 = precision_recall_at_k(y, scores, 3)
    assert abs(top3["precision_at_k"] - (2 / 3)) < 1e-12
    assert top3["recall_at_k"] == 1.0


def test_mask_zeros_missing_modality_embedding():
    torch.manual_seed(0)
    model = HWCRiskForecaster(4, 4, 4, 4, emb_dim=8, fusion_hidden=8, dropout=0.0)
    model.eval()
    features = torch.randn(6, 4)
    full = torch.ones(6, 4)
    missing = full.clone()
    missing[:, 0] = 0
    with torch.no_grad():
        full_logits = model(features, features, features, features, mask=full)
        missing_logits = model(features, features, features, features, mask=missing)
        wildlife = model.gated_embeddings((features, features, features, features), missing)[0]
    assert torch.count_nonzero(wildlife) == 0
    assert not torch.allclose(full_logits, missing_logits)


def test_training_reduces_loss_on_a_learnable_problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 4)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(np.float32)
    model = SingleModalityMLP(4, 16, dropout=0.0)
    before = torch.nn.BCEWithLogitsLoss()(
        model(torch.from_numpy(x[:320])), torch.from_numpy(y[:320])
    ).item()
    fit_torch_model(
        model,
        [x[:320]],
        y[:320],
        [x[320:]],
        y[320:],
        epochs=40,
        batch_size=64,
        lr=0.05,
        weight_decay=0.0,
        patience=40,
        seed=0,
    )
    after = torch.nn.BCEWithLogitsLoss()(
        model(torch.from_numpy(x[:320])), torch.from_numpy(y[:320])
    ).item()
    assert after < before - 0.05


def test_real_incident_labels_follow_the_grid(tmp_path):
    grid = GridSpec(10.0, 76.0, 11.0, 77.0, 0.5)
    path = tmp_path / "incidents.csv"
    pd.DataFrame(
        {"latitude": [10.2, 12.0], "longitude": [76.2, 76.2], "date": ["2020-01-08", "2020-01-08"]}
    ).to_csv(path, index=False)
    source = RealIncidentLabelSource(path, grid)
    frame = pd.DataFrame(
        {
            "cell_id": ["c00_00", "c00_00"],
            "week_start": ["2020-01-06", "2020-01-13"],
        }
    )
    labels = source.assign(frame)
    assert list(labels["label"]) == [1, 0]
    assert source.unmatched == 1


def test_label_source_switch_requires_a_path_for_real_records():
    cfg = {"labels": {"source": "simulated", "simulator": _simulator().params}}
    grid = GridSpec(8, 74, 9, 75, 0.5)
    assert load_label_source(cfg, grid).source_name == "simulated"
    try:
        load_label_source({"labels": {"source": "real", "path": None}}, grid)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_configured_epochs_are_not_capped():
    cfg = load_config()
    assert configured_epochs(cfg) == int(cfg["train"]["epochs"])
    assert configured_epochs(cfg) >= 20
    assert configured_epochs(cfg, override=11) == 11

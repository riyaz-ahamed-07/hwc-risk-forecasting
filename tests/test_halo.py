"""HALO-Net unit tests. They do not download data or fit the full benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.halo.model import HaloNet
from src.halo.simulator_v2 import feature_frame, generate_simulator_frame
from src.halo.triage import choose_tau, miss_rate, triage


def _weather(n_cells: int = 3, n_weeks: int = 40) -> pd.DataFrame:
    rows = []
    weeks = pd.date_range("2020-01-06", periods=n_weeks, freq="7D")
    for i in range(n_cells):
        for week in weeks:
            rows.append(
                {
                    "cell_id": f"c0{i}_00",
                    "week_start": week,
                    "rain_sum": float((i + 1) * 5 + (week.day_of_year % 50)),
                    "t2m_mean": 24.0 + i,
                    "rh_mean": 70.0,
                    "ws_mean": 1.0,
                    "sp_lat": 10.0 + i,
                    "sp_lon": 76.0,
                    "sp_elevation_m": 500.0 + 10 * i,
                    "sp_dist_populated_km": 5.0 + 15 * i,
                }
            )
    return pd.DataFrame(rows)


def _sim_cfg() -> dict:
    return {
        "simulator_v2": {
            "seed": 3,
            "hidden_graph_seed": 4,
            "intercept": -1.2,
            "coef_rain": 0.4,
            "coef_temp": 0.1,
            "coef_season": 0.2,
            "coef_hawkes": 0.5,
            "coef_spill": 0.3,
            "coef_hidden": 0.2,
            "coef_nonlinear": 0.4,
            "rain_threshold": 0.5,
            "noise_std": 0.2,
            "hawkes_decay_weeks": 3.0,
            "spill_decay_weeks": 4.0,
            "memory_weeks": 6,
            "min_history_weeks": 8,
            "coef_report_distance": -0.4,
            "report_rates": [0.6],
        }
    }


def test_reported_label_cannot_exist_without_a_latent_event():
    panel = generate_simulator_frame(_sim_cfg(), _weather())
    y = panel["y_reported_0p6"].to_numpy()
    z = panel["z_true"].to_numpy()
    assert not np.any((y == 1) & (z == 0))
    features = feature_frame(panel, 0.6)
    assert "eta" not in features.columns
    assert "z_true" in features.columns  # evaluation target, not a model input
    assert features["label_note"].eq("SIMULATED").all()


def test_reporting_covariates_do_not_change_true_risk_head():
    torch.manual_seed(0)
    model = HaloNet([4, 3], report_dim=2, d_model=8, n_latents=2, use_moddrop=False)
    model.eval()
    mods = [torch.randn(5, 4), torch.randn(5, 3)]
    mask = torch.ones(5, 2)
    hist = torch.rand(5, 1)
    report_a = torch.zeros(5, 2)
    report_b = torch.ones(5, 2)
    cells = [f"c{i}_00" for i in range(5)]
    with torch.no_grad():
        a = model.forward_week(mods, mask, hist, hist, report_a, cells, {})
        b = model.forward_week(mods, mask, hist, hist, report_b, cells, {})
    assert torch.allclose(a["psi"], b["psi"])
    assert not torch.allclose(a["rho"], b["rho"])


def test_missing_mask_is_not_the_same_as_a_zero_feature():
    torch.manual_seed(0)
    model = HaloNet([4], report_dim=1, d_model=8, n_latents=2, use_moddrop=False, use_mmoe=False)
    model.eval()
    features = torch.randn(4, 4)
    zeros = torch.zeros(4, 4)
    hist = torch.zeros(4, 1)
    report = torch.zeros(4, 1)
    cells = [f"c{i}_00" for i in range(4)]
    with torch.no_grad():
        present = model.forward_week([zeros], torch.ones(4, 1), hist, hist, report, cells, {})
        absent = model.forward_week([features], torch.zeros(4, 1), hist, hist, report, cells, {})
    assert not torch.allclose(present["psi"], absent["psi"])


def test_constant_uncertainty_does_not_delete_no_alerts():
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    decision = triage(scores, np.zeros(4), tau=0.2, k=1)
    assert int(decision["dispatch"].sum()) == 1
    assert decision["no_alert"].tolist() == [False, False, True, True]
    assert int(decision["verify"].sum()) == 1


def test_crc_threshold_is_stricter_than_the_raw_miss_rate():
    from src.halo.triage import legacy_empirical_tau, upper_miss_rate

    y = np.array([1] * 10 + [0] * 10)
    scores = np.array([0.95, 0.90, 0.50, 0.20, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10] + [0.01] * 10)
    raw = legacy_empirical_tau(y, scores, alpha=0.2)
    crc = choose_tau(y, scores, alpha=0.2)
    assert crc <= raw + 1e-12
    assert upper_miss_rate(y, scores, crc) <= 0.2 + 1e-9
    assert upper_miss_rate(y, scores, raw) > 0.2


def test_crc_bound_is_at_most_alpha_on_the_calibration_scores():
    from src.halo.triage import upper_miss_rate

    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.4, 0.3, 0.2, 0.05, 0.1, 0.0, 0.15])
    tau = choose_tau(y, scores, alpha=0.34)
    assert upper_miss_rate(y, scores, tau) <= 0.34 + 1e-9


def test_conformal_tau_respects_the_miss_budget_and_dispatch_size():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.4, 0.3, 0.2, 0.05, 0.1, 0.0, 0.15])
    tau = choose_tau(y, scores, alpha=0.34)
    no_action = scores < tau
    assert miss_rate(y, no_action) <= 0.34 + 1e-9
    decision = triage(scores, np.linspace(0, 1, len(scores)), tau=tau, k=2)
    assert int(decision["dispatch"].sum()) == 2
    assert decision["dispatch"][int(np.argmax(scores))]

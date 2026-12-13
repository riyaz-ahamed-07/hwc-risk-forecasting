"""Redesigned conflict simulator (SIMULATED / SYNTHETIC labels).

The hazard uses lagged weather, self-excitation, and spillover on a hidden
corridor graph that is not the grid adjacency. A reporting layer then thins
the latent events. Settings live in a frozen YAML and are not retuned after
models are trained.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data.acquire import load_power_weekly
from src.data.grid import to_week_start


def grid_neighbors(cell_ids: list[str]) -> dict[str, list[str]]:
    parsed = {}
    for cell in cell_ids:
        body = cell[1:] if str(cell).startswith("c") else str(cell)
        parts = body.split("_")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        parsed[cell] = (int(parts[0]), int(parts[1]))
    out = {cell: [] for cell in cell_ids}
    for cell, (lat_i, lon_i) in parsed.items():
        for other, (olat, olon) in parsed.items():
            if other == cell:
                continue
            if max(abs(lat_i - olat), abs(lon_i - olon)) == 1:
                out[cell].append(other)
    return out


def hidden_corridor(cell_ids: list[str], seed: int) -> dict[str, list[str]]:
    """Spillover graph that is deliberately not the grid adjacency."""
    rng = np.random.default_rng(seed)
    ordered = sorted(cell_ids)
    out = {cell: [] for cell in ordered}
    for i, cell in enumerate(ordered):
        # Two steps along the sorted ring, plus one random non-adjacent partner.
        out[cell].append(ordered[(i + 2) % len(ordered)])
        partner = ordered[int(rng.integers(0, len(ordered)))]
        if partner != cell and partner not in out[cell]:
            out[cell].append(partner)
    return out


def _row_noise(master: int, cell: str, week: str, scale: float) -> float:
    digest = hashlib.sha256(f"simv2|{master}|{cell}|{week}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    return float(np.random.default_rng(seed).normal(0.0, scale))


def _bernoulli(master: int, cell: str, week: str, tag: str, p: float) -> int:
    digest = hashlib.sha256(f"simv2|{tag}|{master}|{cell}|{week}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    return int(np.random.default_rng(seed).random() < p)


def load_weather_panel(raw_dir: Path | None = None) -> pd.DataFrame:
    raw = raw_dir or (ROOT / "data" / "raw" / "main")
    cells = pd.read_csv(raw / "cells.csv")
    weekly = load_power_weekly(cells, raw)
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    static = cells[["cell_id", "sp_lat", "sp_lon", "sp_elevation_m", "sp_dist_populated_km"]]
    return weekly.merge(static, on="cell_id", how="left")


def generate_simulator_frame(cfg: dict, weather: pd.DataFrame) -> pd.DataFrame:
    """Return one row per cell-week with SIMULATED latent and reported labels."""
    sim = cfg["simulator_v2"]
    frame = weather.copy()
    frame["week_start"] = pd.to_datetime(frame["week_start"])
    frame = frame.sort_values(["cell_id", "week_start"]).reset_index(drop=True)
    cells = sorted(frame["cell_id"].unique())
    grid = grid_neighbors(cells)
    hidden = hidden_corridor(cells, int(sim["hidden_graph_seed"]))
    lookback = int(sim["min_history_weeks"])
    decay = float(sim["hawkes_decay_weeks"])
    spill_decay = float(sim["spill_decay_weeks"])
    memory = int(sim["memory_weeks"])
    master = int(sim["seed"])
    sigma = float(sim["noise_std"])

    # Cell-level hidden field. Not written into model feature columns.
    lats = frame.groupby("cell_id")["sp_lat"].first()
    lons = frame.groupby("cell_id")["sp_lon"].first()
    field = np.sin(np.radians(lats.to_numpy() * 12.0)) * np.cos(np.radians(lons.to_numpy() * 9.0))
    field = (field - field.mean()) / (field.std() + 1e-6)
    hidden_field = dict(zip(lats.index.astype(str), field))

    pieces = []
    for cell, sub in frame.groupby("cell_id", sort=False):
        sub = sub.sort_values("week_start").copy()
        rain = sub["rain_sum"].to_numpy(dtype=float)
        temp = sub["t2m_mean"].to_numpy(dtype=float)
        rain_lag = pd.Series(rain).shift(1)
        # Past-only rolling drivers (weeks t-8..t-2 are inside a shift-2 rolling window).
        rain_drive = rain_lag.shift(1).rolling(6, min_periods=6).mean().to_numpy()
        temp_drive = pd.Series(temp).shift(2).rolling(6, min_periods=6).mean().to_numpy()
        weeks = pd.to_datetime(sub["week_start"])
        woy = weeks.dt.isocalendar().week.to_numpy().astype(float)
        season = np.sin(2.0 * np.pi * woy / 53.0)
        dist = float(sub["sp_dist_populated_km"].iloc[0])
        z = np.zeros(len(sub), dtype=int)
        pz = np.full(len(sub), np.nan)
        eta_clean = np.full(len(sub), np.nan)
        for i in range(len(sub)):
            if i < lookback or not np.isfinite(rain_drive[i]):
                continue
            own = 0.0
            for k in range(1, memory + 1):
                if i - k < 0:
                    break
                own += np.exp(-k / decay) * z[i - k]
            spill = 0.0
            for nb in hidden.get(str(cell), []):
                # Neighbour series is filled after the loop; use a second pass.
                spill += 0.0
            rain_term = float(rain_drive[i])
            excess = max(0.0, rain_term / 20.0 - float(sim["rain_threshold"]))
            nl = excess / (1.0 + excess)
            eta = (
                float(sim["intercept"])
                + float(sim["coef_rain"]) * (rain_term / 20.0)
                + float(sim["coef_temp"]) * ((temp_drive[i] - 25.0) / 5.0)
                + float(sim["coef_season"]) * float(season[i])
                + float(sim["coef_hawkes"]) * own
                + float(sim["coef_hidden"]) * float(hidden_field[str(cell)])
                + float(sim["coef_nonlinear"]) * nl
            )
            eta_clean[i] = eta
        sub = sub.copy()
        sub["rain_drive"] = rain_drive
        sub["temp_drive"] = temp_drive
        sub["season"] = season
        sub["eta_partial"] = eta_clean
        sub["dist_km"] = dist
        pieces.append(sub)
    panel = pd.concat(pieces, ignore_index=True)
    panel["cell_id"] = panel["cell_id"].astype(str)
    # Second pass adds hidden spillover now that every cell's latent path can be built in lockstep.
    panel = _apply_latent_process(panel, hidden, sim, hidden_field, master, sigma, memory, decay, spill_decay)
    panel["grid_degree"] = panel["cell_id"].map(lambda c: len(grid.get(c, [])))
    panel["label_is_synthetic"] = 1
    panel["label_note"] = "SIMULATED"
    return panel


def _apply_latent_process(panel, hidden, sim, hidden_field, master, sigma, memory, decay, spill_decay):
    panel = panel.sort_values(["week_start", "cell_id"]).reset_index(drop=True)
    weeks = list(pd.to_datetime(panel["week_start"]).drop_duplicates().sort_values())
    cells = sorted(panel["cell_id"].unique())
    index = {(c, pd.Timestamp(w)): i for i, (c, w) in enumerate(zip(panel["cell_id"], pd.to_datetime(panel["week_start"])))}
    z = np.zeros(len(panel), dtype=int)
    pz = np.full(len(panel), np.nan)
    eta_out = np.full(len(panel), np.nan)
    noise = np.zeros(len(panel))
    history = {c: [] for c in cells}  # list of past z aligned to week order
    week_pos = {c: 0 for c in cells}
    # Precompute per-row partial eta (no hawkes/spill).
    partial = panel["eta_partial"].to_numpy(dtype=float)
    for w in weeks:
        for c in cells:
            i = index.get((c, pd.Timestamp(w)))
            if i is None or not np.isfinite(partial[i]):
                history[c].append(0)
                continue
            own = 0.0
            past = history[c]
            for k in range(1, memory + 1):
                if len(past) - k < 0:
                    break
                own += np.exp(-k / decay) * past[-k]
            spill = 0.0
            for nb in hidden.get(c, []):
                nb_past = history.get(nb, [])
                for k in range(1, memory + 1):
                    if len(nb_past) - k < 0:
                        break
                    spill += np.exp(-k / spill_decay) * nb_past[-k]
            spill = spill / max(1, len(hidden.get(c, [])))
            eta = partial[i] + float(sim["coef_hawkes"]) * own + float(sim["coef_spill"]) * spill
            # partial already excluded hawkes; coef_hawkes is applied here only.
            eps = _row_noise(master, c, str(pd.Timestamp(w).date()), sigma)
            prob = 1.0 / (1.0 + np.exp(-(eta + eps)))
            prob = float(np.clip(prob, 1e-6, 1 - 1e-6))
            draw = _bernoulli(master, c, str(pd.Timestamp(w).date()), "z", prob)
            z[i] = draw
            pz[i] = 1.0 / (1.0 + np.exp(-eta))  # noise-marginalised generative probability
            eta_out[i] = eta
            noise[i] = eps
            history[c].append(draw)
    panel["z_true"] = z
    panel["p_z"] = pz
    panel["eta"] = eta_out
    panel["noise"] = noise
    # Reporting layer. Road/settlement distance is the reporting covariate.
    dist = panel["sp_dist_populated_km"].to_numpy(dtype=float)
    dist_z = (dist - np.nanmean(dist)) / (np.nanstd(dist) + 1e-6)
    rates = [float(r) for r in sim["report_rates"]]
    for rate in rates:
        if rate >= 0.999:
            rho = np.ones(len(panel))
        else:
            logit = np.log(rate / (1.0 - rate)) + float(sim["coef_report_distance"]) * dist_z
            rho = 1.0 / (1.0 + np.exp(-logit))
        y = np.zeros(len(panel), dtype=int)
        for i, (cell, week, zi, ri) in enumerate(
            zip(panel["cell_id"], pd.to_datetime(panel["week_start"]), z, rho)
        ):
            if zi == 0 or not np.isfinite(panel["p_z"].iloc[i]):
                y[i] = 0
                continue
            y[i] = _bernoulli(master, str(cell), str(pd.Timestamp(week).date()), f"y{rate}", float(ri))
        tag = str(rate).replace(".", "p")
        panel[f"rho_{tag}"] = rho
        panel[f"y_reported_{tag}"] = y
        panel[f"p_y_{tag}"] = panel["p_z"] * rho
    panel = panel.loc[np.isfinite(panel["p_z"])].reset_index(drop=True)
    return panel


def persistence_lift(z: np.ndarray, cell: np.ndarray) -> float:
    df = pd.DataFrame({"z": z, "cell": cell})
    df["lag"] = df.groupby("cell")["z"].shift(1)
    df = df.dropna()
    base = float(df["z"].mean())
    cond = float(df.loc[df["lag"] == 1, "z"].mean()) if (df["lag"] == 1).any() else float("nan")
    if base <= 0:
        return float("nan")
    return cond / base


def feature_frame(panel: pd.DataFrame, report_rate: float) -> pd.DataFrame:
    """Lagged features only. Target-week weather and latent z are not included."""
    tag = str(report_rate).replace(".", "p")
    ycol = f"y_reported_{tag}"
    frame = panel.sort_values(["cell_id", "week_start"]).copy()
    decay_w = np.exp(-np.arange(1, 13) / 3.0)
    built = []
    for _, sub in frame.groupby("cell_id", sort=False):
        sub = sub.sort_values("week_start").copy()
        y = sub[ycol].astype(float)
        rain = sub["rain_sum"].astype(float)
        temp = sub["t2m_mean"].astype(float)
        rh = sub["rh_mean"].astype(float)
        sub["hist_y_lag1"] = y.shift(1)
        sub["hist_y_roll4"] = y.shift(1).rolling(4, min_periods=4).mean()
        sub["hist_y_roll12"] = y.shift(1).rolling(12, min_periods=4).mean()
        vals = y.to_numpy(dtype=float)
        decayed = np.full(len(sub), np.nan)
        for i in range(len(sub)):
            if i < 4:
                continue
            window = vals[max(0, i - 12) : i][::-1]
            w = decay_w[: len(window)]
            decayed[i] = float(np.dot(window, w) / w.sum())
        sub["hist_y_decay"] = decayed
        sub["rain_lag1"] = rain.shift(1)
        sub["t2m_lag1"] = temp.shift(1)
        sub["rh_lag1"] = rh.shift(1)
        sub["rain_roll8"] = rain.shift(1).rolling(8, min_periods=4).mean()
        sub["rain_roll26"] = rain.shift(1).rolling(26, min_periods=8).mean()
        sub["t2m_roll26"] = temp.shift(1).rolling(26, min_periods=8).mean()
        built.append(sub)
    frame = pd.concat(built, ignore_index=True)
    frame["week_start"] = pd.to_datetime(frame["week_start"])
    # Grid-neighbour mean of lagged reported events.
    neighbors = grid_neighbors(sorted(frame["cell_id"].astype(str).unique()))
    lookup = frame.set_index(["cell_id", "week_start"])["hist_y_decay"]
    nbr = []
    for cell, week in zip(frame["cell_id"], pd.to_datetime(frame["week_start"])):
        vals = []
        for nb in neighbors.get(str(cell), []):
            key = (nb, pd.Timestamp(week))
            if key not in lookup.index:
                continue
            value = lookup.loc[key]
            value = float(value) if np.isscalar(value) else float(np.nanmean(np.atleast_1d(np.asarray(value, dtype=float))))
            if np.isfinite(value):
                vals.append(value)
        nbr.append(float(np.mean(vals)) if vals else 0.0)
    frame["nbr_hist_decay"] = nbr
    woy = pd.to_datetime(frame["week_start"]).dt.isocalendar().week.to_numpy().astype(float)
    frame["week_sin"] = np.sin(2 * np.pi * woy / 53.0)
    frame["week_cos"] = np.cos(2 * np.pi * woy / 53.0)
    # Wildlife effort mask: a zero GBIF count is missing, not a filled zero.
    # This simulator track has no GBIF column; the mask is explicit and empty.
    frame["wildlife_observed"] = 0.0
    frame["wildlife_effort"] = np.nan
    frame["y"] = frame[ycol].astype(int)
    frame["report_rate"] = report_rate
    keep = [
        "cell_id",
        "week_start",
        "sp_lat",
        "sp_lon",
        "sp_elevation_m",
        "sp_dist_populated_km",
        "rain_lag1",
        "t2m_lag1",
        "rh_lag1",
        "rain_roll8",
        "rain_roll26",
        "t2m_roll26",
        "week_sin",
        "week_cos",
        "hist_y_lag1",
        "hist_y_roll4",
        "hist_y_roll12",
        "hist_y_decay",
        "nbr_hist_decay",
        "wildlife_observed",
        "wildlife_effort",
        "y",
        "z_true",
        "p_z",
        f"rho_{tag}",
        f"p_y_{tag}",
        "label_is_synthetic",
        "label_note",
        "report_rate",
    ]
    out = frame.loc[frame["hist_y_roll4"].notna() & frame["rain_roll8"].notna(), keep].copy()
    out = out.rename(columns={f"rho_{tag}": "rho", f"p_y_{tag}": "p_y"})
    out["week_start"] = pd.to_datetime(out["week_start"]).dt.strftime("%Y-%m-%d")
    return out


def build_and_save(config_path: str | None = None, require_frozen: bool = True) -> Path:
    cfg = load_config(config_path or ROOT / "experiments" / "configurations" / "sim_v2_frozen.yaml")
    if require_frozen and not cfg.get("simulator_v2", {}).get("frozen", False):
        raise RuntimeError("simulator_v2.frozen must be true before a benchmark build")
    weather = load_weather_panel(ROOT / cfg["simulator_v2"]["raw_dir"])
    panel = generate_simulator_frame(cfg, weather)
    out = ROOT / cfg["simulator_v2"]["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    from sklearn.metrics import roc_auc_score

    ok = panel["p_z"].notna()
    diagnostics = {
        "label": "SIMULATED",
        "frozen": True,
        "n_rows_with_probability": int(ok.sum()),
        "z_positive_rate": float(panel.loc[ok, "z_true"].mean()),
        "oracle_roc_auc_z": float(roc_auc_score(panel.loc[ok, "z_true"], panel.loc[ok, "p_z"])),
        "persistence_lift_z": float(
            persistence_lift(panel.loc[ok, "z_true"].to_numpy(), panel.loc[ok, "cell_id"].to_numpy())
        ),
        "report_rates": {},
    }
    for rate in cfg["simulator_v2"]["report_rates"]:
        tag = str(rate).replace(".", "p")
        yy = panel.loc[ok, f"y_reported_{tag}"]
        pp = panel.loc[ok, f"p_y_{tag}"]
        diagnostics["report_rates"][str(rate)] = {
            "positive_rate": float(yy.mean()),
            "mean_rho": float(panel.loc[ok, f"rho_{tag}"].mean()),
            "oracle_roc_auc_y": float(roc_auc_score(yy, pp)),
        }
    import json
    (out / "simulator_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    panel.to_csv(out / "simulator_panel.csv", index=False)
    for rate in cfg["simulator_v2"]["report_rates"]:
        feat = feature_frame(panel, float(rate))
        feat.to_csv(out / f"features_report_{str(rate).replace('.', 'p')}.csv", index=False)
    return out

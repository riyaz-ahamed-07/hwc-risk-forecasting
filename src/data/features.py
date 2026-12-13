"""Leakage-safe cell-week features.

Row (cell, week t) is a forecast issued at the start of week t for that same
7-day week. Wildlife and weather features are lags and rolling windows of weeks
strictly before t. The label may use week-t wildlife and weather only inside
the label source.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.data.labels import LabelSource

SPECIES_ORDER = ("elephant", "leopard", "tiger", "boar")
MODALITY_ORDER = ("wildlife", "environment", "spatial", "historical")


def _weeks_since_positive(labels: np.ndarray, cap: int) -> np.ndarray:
    """Gap, in weeks, since the previous positive label. Does not use the current label."""
    out = np.empty(len(labels), dtype=np.float64)
    last = -10**9
    for i, y in enumerate(labels):
        gap = i - last
        if last < 0 or gap > cap:
            out[i] = float(cap)
        else:
            out[i] = float(gap)
        if int(y) == 1:
            last = i
    return out


def assemble_supervised_table(
    weekly: pd.DataFrame,
    static: pd.DataFrame,
    label_source: LabelSource,
    lookback_weeks: int,
    hist_cap_weeks: int,
    species: Iterable[str] = SPECIES_ORDER,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return modeling table, label-audit table, and a schema dict.

    `weekly` must contain one row per cell-week with columns
    cell_id, week_start, n_{species}, t2m_mean, rain_sum, rh_mean, ws_mean.
    `static` must contain cell_id, sp_lat, sp_lon, sp_elevation_m, sp_dist_populated_km.
    """
    species = list(species)
    count_cols = [f"n_{s}" for s in species]
    required = ["cell_id", "week_start", "t2m_mean", "rain_sum", "rh_mean", "ws_mean", *count_cols]
    missing = [c for c in required if c not in weekly.columns]
    if missing:
        raise ValueError(f"weekly table missing columns: {missing}")
    frame = weekly.copy()
    frame["week_start"] = pd.to_datetime(frame["week_start"])
    dup = frame.duplicated(["cell_id", "week_start"])
    if dup.any():
        raise ValueError("weekly table has duplicate cell-week rows")
    static_cols = ["cell_id", "sp_lat", "sp_lon", "sp_elevation_m", "sp_dist_populated_km"]
    frame = frame.merge(static[static_cols], on="cell_id", how="left")
    if frame["sp_dist_populated_km"].isna().any():
        raise ValueError("static spatial fields missing for at least one cell")

    frame["tw_wildlife_count"] = frame[count_cols].sum(axis=1).astype(float)
    frame["tw_rain_mm"] = frame["rain_sum"].astype(float)
    frame["tw_monsoon"] = frame["week_start"].dt.month.isin([6, 7, 8, 9, 10]).astype(float)
    woy = frame["week_start"].dt.isocalendar().week.to_numpy().astype(float)
    ang = 2.0 * np.pi * woy / 53.0
    frame["env_week_sin"] = np.sin(ang)
    frame["env_week_cos"] = np.cos(ang)

    assigned = label_source.assign(frame)
    frame["label"] = assigned["label"].to_numpy()
    frame["probability"] = assigned["probability"].to_numpy()
    frame["noise"] = assigned["noise"].to_numpy()
    frame["human_proximity"] = assigned["human_proximity"].to_numpy()
    frame["label_is_synthetic"] = int(label_source.is_synthetic)

    parts: list[pd.DataFrame] = []
    for _, sub in frame.groupby("cell_id", sort=False):
        sub = sub.sort_values("week_start").copy()
        for sp in species:
            series = sub[f"n_{sp}"].astype(float)
            sub[f"wl_{sp}_lag1"] = series.shift(1)
            sub[f"wl_{sp}_roll{lookback_weeks}"] = (
                series.shift(1).rolling(lookback_weeks, min_periods=lookback_weeks).sum()
            )
        for col, name, how in (
            ("t2m_mean", "env_t2m", "mean"),
            ("rain_sum", "env_rain", "sum"),
            ("rh_mean", "env_rh", "mean"),
            ("ws_mean", "env_ws", "mean"),
        ):
            series = sub[col].astype(float)
            sub[f"{name}_lag1"] = series.shift(1)
            roller = series.shift(1).rolling(lookback_weeks, min_periods=lookback_weeks)
            sub[f"{name}_roll{lookback_weeks}"] = roller.sum() if how == "sum" else roller.mean()
        sub["hist_label_lag1"] = sub["label"].astype(float).shift(1)
        sub[f"hist_label_roll{lookback_weeks}"] = (
            sub["label"].astype(float).shift(1).rolling(lookback_weeks, min_periods=lookback_weeks).mean()
        )
        sub["hist_weeks_since"] = _weeks_since_positive(sub["label"].to_numpy(), hist_cap_weeks)
        parts.append(sub)
    full = pd.concat(parts, ignore_index=True)
    history_ok = full[f"wl_{species[0]}_roll{lookback_weeks}"].notna()
    supervised = full.loc[history_ok].copy()

    wildlife_cols = [f"wl_{sp}_lag1" for sp in species] + [
        f"wl_{sp}_roll{lookback_weeks}" for sp in species
    ]
    env_cols = [
        "env_t2m_lag1",
        f"env_t2m_roll{lookback_weeks}",
        "env_rain_lag1",
        f"env_rain_roll{lookback_weeks}",
        "env_rh_lag1",
        f"env_rh_roll{lookback_weeks}",
        "env_ws_lag1",
        f"env_ws_roll{lookback_weeks}",
        "env_week_sin",
        "env_week_cos",
    ]
    spatial_cols = ["sp_lat", "sp_lon", "sp_elevation_m", "sp_dist_populated_km"]
    hist_cols = ["hist_label_lag1", f"hist_label_roll{lookback_weeks}", "hist_weeks_since"]
    feature_groups = {
        "wildlife": wildlife_cols,
        "environment": env_cols,
        "spatial": spatial_cols,
        "historical": hist_cols,
    }
    model_cols = ["cell_id", "week_start", "label", "label_is_synthetic"]
    for group in MODALITY_ORDER:
        model_cols.extend(feature_groups[group])
    modeling = supervised[model_cols].copy()
    modeling["week_start"] = modeling["week_start"].dt.strftime("%Y-%m-%d")
    if any(c.startswith("tw_") for c in modeling.columns):
        raise RuntimeError("target-window columns leaked into the modeling table")

    audit_cols = [
        "cell_id",
        "week_start",
        "label",
        "label_is_synthetic",
        "tw_wildlife_count",
        "tw_rain_mm",
        "tw_monsoon",
        "human_proximity",
        "probability",
        "noise",
        "sp_dist_populated_km",
    ]
    audit = supervised[audit_cols].copy()
    audit["week_start"] = pd.to_datetime(audit["week_start"]).dt.strftime("%Y-%m-%d")

    schema = {
        "unit": "grid cell x week",
        "forecast_horizon_days": 7,
        "label_column": "label",
        "label_is_synthetic": bool(label_source.is_synthetic),
        "label_source": label_source.source_name,
        "feature_groups": feature_groups,
        "forbidden_feature_prefixes": ["tw_"],
        "lookback_weeks": int(lookback_weeks),
        "hist_cap_weeks": int(hist_cap_weeks),
        "species": species,
        "n_rows": int(len(modeling)),
        "n_cells": int(modeling["cell_id"].nunique()),
        "week_min": str(modeling["week_start"].min()) if len(modeling) else None,
        "week_max": str(modeling["week_start"].max()) if len(modeling) else None,
        "positive_rate": float(modeling["label"].mean()) if len(modeling) else None,
        "n_positive": int(modeling["label"].sum()) if len(modeling) else 0,
    }
    return modeling, audit, schema


def active_feature_columns(schema: dict, modalities: dict) -> dict[str, list[str]]:
    """Feature columns whose modality flag is true. Ignores every other column."""
    selected = {}
    for name in MODALITY_ORDER:
        if not bool(modalities.get(name, False)):
            continue
        cols = list(schema["feature_groups"][name])
        bad = [c for c in cols if c.startswith("tw_")]
        if bad:
            raise ValueError(f"refusing target-window columns in features: {bad}")
        selected[name] = cols
    if not selected:
        raise ValueError("at least one modality must be enabled")
    return selected

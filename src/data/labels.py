"""Pluggable conflict labels.

`labels.source` is `simulated` or `real`.

Simulated labels are a transparent Bernoulli draw. They are not observed
human–wildlife conflict incidents. Real labels rasterise an incident CSV onto
the same cell-week grid without changing feature construction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.grid import GridSpec, to_week_start


def synthetic_label_statement(params: dict) -> str:
    """Exact disclosure paragraph. Coefficients are read from config, not hard-coded here."""
    p = params
    return (
        "SYNTHETIC LABELS — these are not observed human-wildlife conflict incidents. "
        "No open HWC incident table was used. For each grid cell and target week t the "
        "simulator draws y_t ~ Bernoulli(sigmoid(eta_t)), where "
        "eta_t = intercept "
        "+ coef_log_wildlife * log(1 + wildlife_count_t) "
        "+ coef_rainfall_per_50mm * (rain_mm_t / 50) "
        "+ coef_monsoon * monsoon_t "
        "+ coef_human * human_t "
        "+ coef_interaction * log(1 + wildlife_count_t) * human_t "
        "+ Normal(0, noise_std). "
        "wildlife_count_t is the sum of retained GBIF occurrence counts of the configured "
        "species in that cell during week t. rain_mm_t is NASA POWER rainfall summed over "
        "week t. monsoon_t is 1 when the Monday of week t falls in June–October. "
        "human_t = exp(-distance_to_nearest_populated_place_km / human_distance_scale_km), "
        "using Natural Earth populated places. "
        "The Normal noise and the Bernoulli draw are seeded per cell-week from simulator.seed "
        "so the labels do not depend on row order. "
        f"Coefficients used: intercept={p['intercept']}, "
        f"coef_log_wildlife={p['coef_log_wildlife']}, "
        f"coef_rainfall_per_50mm={p['coef_rainfall_per_50mm']}, "
        f"coef_monsoon={p['coef_monsoon']}, "
        f"coef_human={p['coef_human']}, "
        f"coef_interaction={p['coef_interaction']}, "
        f"noise_std={p['noise_std']}, "
        f"human_distance_scale_km={p['human_distance_scale_km']}, "
        f"seed={p['seed']}. "
        "Model features never include wildlife_count_t, rain_mm_t, monsoon_t, eta_t, or the noise. "
        "They use only lags from weeks before t, the calendar of week t, and static spatial fields. "
        "To swap in real incidents later, set labels.source to real and labels.path to a CSV with "
        "either (cell_id, week_start, label), (cell_id, week_start) for positive incidents, "
        "or (latitude, longitude, date) for positive incidents. Rebuild the table; do not retrain "
        "on the synthetic column."
    )


def _row_seed(master: int, cell_id: str, week_start: str) -> int:
    import hashlib

    digest = hashlib.sha256(f"{master}|{cell_id}|{week_start}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


class LabelSource(ABC):
    source_name: str
    is_synthetic: bool

    @abstractmethod
    def assign(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a frame indexed like `frame` with columns label, probability, noise."""


class SimulatedLabelSource(LabelSource):
    source_name = "simulated"
    is_synthetic = True

    def __init__(self, params: dict) -> None:
        required = [
            "seed",
            "intercept",
            "coef_log_wildlife",
            "coef_rainfall_per_50mm",
            "coef_monsoon",
            "coef_human",
            "coef_interaction",
            "noise_std",
            "human_distance_scale_km",
        ]
        missing = [k for k in required if k not in params]
        if missing:
            raise ValueError(f"labels.simulator missing keys: {missing}")
        self.params = params

    def assign(self, frame: pd.DataFrame) -> pd.DataFrame:
        need = ["cell_id", "week_start", "tw_wildlife_count", "tw_rain_mm", "tw_monsoon", "sp_dist_populated_km"]
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise ValueError(f"Simulator inputs missing from frame: {missing}")
        wildlife = frame["tw_wildlife_count"].to_numpy(dtype=float)
        rain = frame["tw_rain_mm"].to_numpy(dtype=float)
        monsoon = frame["tw_monsoon"].to_numpy(dtype=float)
        dist = frame["sp_dist_populated_km"].to_numpy(dtype=float)
        log_w = np.log1p(np.clip(wildlife, 0, None))
        scale = float(self.params["human_distance_scale_km"])
        human = np.exp(-np.clip(dist, 0, None) / scale)
        rain_term = np.nan_to_num(rain, nan=0.0) / 50.0
        eta = (
            float(self.params["intercept"])
            + float(self.params["coef_log_wildlife"]) * log_w
            + float(self.params["coef_rainfall_per_50mm"]) * rain_term
            + float(self.params["coef_monsoon"]) * monsoon
            + float(self.params["coef_human"]) * human
            + float(self.params["coef_interaction"]) * log_w * human
        )
        master = int(self.params["seed"])
        noise_std = float(self.params["noise_std"])
        noise = np.empty(len(frame), dtype=float)
        labels = np.empty(len(frame), dtype=int)
        weeks = pd.to_datetime(frame["week_start"]).dt.strftime("%Y-%m-%d")
        for i, (cell, week) in enumerate(zip(frame["cell_id"].astype(str), weeks)):
            rng = np.random.default_rng(_row_seed(master, cell, week))
            noise[i] = float(rng.normal(0.0, noise_std))
            prob = 1.0 / (1.0 + np.exp(-(eta[i] + noise[i])))
            prob = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
            labels[i] = int(rng.binomial(1, prob))
        probability = 1.0 / (1.0 + np.exp(-(eta + noise)))
        return pd.DataFrame(
            {
                "label": labels,
                "probability": probability,
                "noise": noise,
                "human_proximity": human,
            },
            index=frame.index,
        )


class RealIncidentLabelSource(LabelSource):
    """Rasterise an incident file onto cell-weeks. Positive rows are incidents.

    Accepted schemas (header names, case-sensitive):
    - cell_id, week_start, label
    - cell_id, week_start            (each row is one positive incident)
    - latitude, longitude, date      (each row is one positive incident)
    """

    source_name = "real"
    is_synthetic = False

    def __init__(self, path: str | Path, grid: GridSpec) -> None:
        self.path = Path(path)
        self.grid = grid
        if not self.path.exists():
            raise FileNotFoundError(
                f"labels.source is real but labels.path does not exist: {self.path}"
            )
        self.incidents = pd.read_csv(self.path)
        self.unmatched = 0
        self.n_incidents = int(len(self.incidents))

    def _positive_keys(self) -> set[tuple[str, str]]:
        cols = set(self.incidents.columns)
        if {"cell_id", "week_start", "label"}.issubset(cols):
            labeled = self.incidents.copy()
            labeled["week_start"] = pd.to_datetime(labeled["week_start"]).dt.strftime("%Y-%m-%d")
            positives = labeled.loc[labeled["label"].astype(int) == 1, ["cell_id", "week_start"]]
            return set(zip(positives["cell_id"].astype(str), positives["week_start"].astype(str)))
        if {"cell_id", "week_start"}.issubset(cols) and "label" not in cols:
            tmp = self.incidents.copy()
            tmp["week_start"] = pd.to_datetime(tmp["week_start"]).dt.strftime("%Y-%m-%d")
            return set(zip(tmp["cell_id"].astype(str), tmp["week_start"].astype(str)))
        if {"latitude", "longitude", "date"}.issubset(cols):
            lat = self.incidents["latitude"].to_numpy(dtype=float)
            lon = self.incidents["longitude"].to_numpy(dtype=float)
            lat_i, lon_i, valid = self.grid.cell_index(lat, lon)
            self.unmatched = int((~valid).sum())
            keys: set[tuple[str, str]] = set()
            weeks = to_week_start(self.incidents["date"]).dt.strftime("%Y-%m-%d")
            for i in range(len(self.incidents)):
                if not valid[i]:
                    continue
                cell = self.grid.cell_id(int(lat_i[i]), int(lon_i[i]))
                keys.add((cell, str(weeks.iloc[i])))
            if self.n_incidents > 0 and not keys:
                raise ValueError(
                    "None of the real incidents fell inside the study grid. "
                    "Check latitude/longitude and the study bounding box."
                )
            return keys
        raise ValueError(
            "Real incident CSV must have either "
            "(cell_id, week_start, label), (cell_id, week_start) for positive incidents, "
            "or (latitude, longitude, date) for positive incidents. "
            f"Got columns: {sorted(cols)}"
        )

    def assign(self, frame: pd.DataFrame) -> pd.DataFrame:
        keys = self._positive_keys()
        weeks = pd.to_datetime(frame["week_start"]).dt.strftime("%Y-%m-%d")
        labels = [
            1 if (str(cell), str(week)) in keys else 0
            for cell, week in zip(frame["cell_id"].astype(str), weeks)
        ]
        return pd.DataFrame(
            {
                "label": np.asarray(labels, dtype=int),
                "probability": np.full(len(frame), np.nan),
                "noise": np.full(len(frame), np.nan),
                "human_proximity": np.full(len(frame), np.nan),
            },
            index=frame.index,
        )


def load_label_source(cfg: dict, grid: GridSpec) -> LabelSource:
    """Build the labeler named by labels.source. Real vs simulated is the only switch."""
    spec = cfg["labels"]
    source = str(spec["source"]).strip().lower()
    if source == "simulated":
        return SimulatedLabelSource(spec["simulator"])
    if source == "real":
        path = spec.get("path")
        if not path:
            raise ValueError("labels.path is required when labels.source is real")
        return RealIncidentLabelSource(path, grid)
    raise ValueError(f"labels.source must be 'simulated' or 'real', got {source!r}")

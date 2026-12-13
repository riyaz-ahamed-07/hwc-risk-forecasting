"""Grid, week, and distance helpers shared by download, labels, and features."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GridSpec:
    lat_min: float
    lon_min: float
    lat_max: float
    lon_max: float
    cell_deg: float

    @classmethod
    def from_config(cls, cfg: dict) -> "GridSpec":
        study = cfg["study"]
        return cls(
            lat_min=float(study["lat_min"]),
            lon_min=float(study["lon_min"]),
            lat_max=float(study["lat_max"]),
            lon_max=float(study["lon_max"]),
            cell_deg=float(study["cell_deg"]),
        )

    @property
    def n_lat(self) -> int:
        return _n_cells(self.lat_max - self.lat_min, self.cell_deg)

    @property
    def n_lon(self) -> int:
        return _n_cells(self.lon_max - self.lon_min, self.cell_deg)

    def cell_index(self, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        lat_i = np.floor((lat - self.lat_min) / self.cell_deg).astype(int)
        lon_i = np.floor((lon - self.lon_min) / self.cell_deg).astype(int)
        lat_i = np.where(np.isclose(lat, self.lat_max), self.n_lat - 1, lat_i)
        lon_i = np.where(np.isclose(lon, self.lon_max), self.n_lon - 1, lon_i)
        valid = (
            (lat >= self.lat_min)
            & (lat <= self.lat_max)
            & (lon >= self.lon_min)
            & (lon <= self.lon_max)
            & (lat_i >= 0)
            & (lat_i < self.n_lat)
            & (lon_i >= 0)
            & (lon_i < self.n_lon)
        )
        return lat_i, lon_i, valid

    def cell_id(self, lat_i: int, lon_i: int) -> str:
        return f"c{int(lat_i):02d}_{int(lon_i):02d}"

    def center(self, lat_i: int, lon_i: int) -> tuple[float, float]:
        lat = self.lat_min + (int(lat_i) + 0.5) * self.cell_deg
        lon = self.lon_min + (int(lon_i) + 0.5) * self.cell_deg
        return float(lat), float(lon)

    def parse_cell_id(self, cell_id: str) -> tuple[int, int]:
        body = cell_id[1:] if cell_id.startswith("c") else cell_id
        lat_s, lon_s = body.split("_")
        return int(lat_s), int(lon_s)


def _n_cells(span: float, step: float) -> int:
    return int(math.ceil(round(span / step, 6)))


def _dow(stamp: pd.Timestamp) -> int:
    return int(stamp.day_of_week)


def to_week_start(dates: pd.Series) -> pd.Series:
    """Monday on or before each timestamp (weeks starting Monday)."""
    dt = pd.to_datetime(dates)
    return (dt - pd.to_timedelta(dt.dt.day_of_week, unit="D")).dt.normalize()


def study_week_starts(date_start: str, date_end: str) -> pd.DatetimeIndex:
    """Complete Monday–Sunday weeks fully inside [date_start, date_end]."""
    start = pd.Timestamp(date_start)
    end = pd.Timestamp(date_end)
    if _dow(start) == 0:
        first = start
    else:
        first = start + pd.Timedelta(days=int((7 - _dow(start)) % 7))
    last_sunday = end - pd.Timedelta(days=int((_dow(end) - 6) % 7))
    last_monday = last_sunday - pd.Timedelta(days=6)
    if last_monday < first:
        raise ValueError("Study window does not contain a complete Monday–Sunday week")
    return pd.date_range(first, last_monday, freq="7D")


def haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    radius = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

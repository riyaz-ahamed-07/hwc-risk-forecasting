"""Parsers for open conflict tracks. Raw files stay in data/hwc_shift_raw."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT
from src.data.grid import to_week_start


def _cell_from_latlon(lat: np.ndarray, lon: np.ndarray, deg: float) -> np.ndarray:
    lat_i = np.floor(np.asarray(lat, dtype=float) / deg).astype(int)
    lon_i = np.floor(np.asarray(lon, dtype=float) / deg).astype(int)
    return np.array([f"c{a}_{b}" for a, b in zip(lat_i, lon_i)])


def _events(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "source",
        "region",
        "cell_id",
        "latitude",
        "longitude",
        "week_start",
        "species_group",
        "event_type",
        "reporting_source",
        "date_precision",
        "licence",
        "doi",
    ]
    for col in columns:
        if col not in frame.columns:
            frame[col] = np.nan
    return frame[columns]


def load_mudumalai(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    week = to_week_start(df["date"])
    return _events(
        pd.DataFrame(
            {
                "source": "mudumalai",
                "region": "india_mudumalai",
                "cell_id": _cell_from_latlon(df["latitude"], df["longitude"], 0.05),
                "latitude": df["latitude"],
                "longitude": df["longitude"],
                "week_start": week,
                "species_group": "elephant",
                "event_type": "crop",
                "reporting_source": "survey",
                "date_precision": "day",
                "licence": "CC BY 4.0",
                "doi": "10.17632/nfzgdcw8d4.1",
            }
        )
    )


def load_dudhwa(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    week = to_week_start(df["date"])
    return _events(
        pd.DataFrame(
            {
                "source": "dudhwa",
                "region": "india_dudhwa",
                "cell_id": _cell_from_latlon(df["latitude"], df["longitude"], 0.5),
                "latitude": df["latitude"],
                "longitude": df["longitude"],
                "week_start": week,
                "species_group": "big_cat",
                "event_type": "human_injury",
                "reporting_source": "administrative",
                "date_precision": "day",
                "licence": "CC0 1.0",
                "doi": "10.7910/DVN/M0LZRI",
            }
        )
    )


def load_karnataka(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        data = archive.read("NewspaperRecords.xlsx")
    frame = pd.read_excel(io.BytesIO(data))
    frame = frame.dropna(subset=["Lat", "Long", "Date"])
    week = to_week_start(frame["Date"])
    kind = frame["Categories"].astype(str).str.lower()
    event = np.where(kind.str.contains("human"), "human_injury", np.where(kind.str.contains("attack"), "livestock", "sighting"))
    return _events(
        pd.DataFrame(
            {
                "source": "karnataka_leopard",
                "region": "india_karnataka",
                "cell_id": _cell_from_latlon(frame["Lat"], frame["Long"], 0.1),
                "latitude": frame["Lat"],
                "longitude": frame["Long"],
                "week_start": week,
                "species_group": "big_cat",
                "event_type": event,
                "reporting_source": "media",
                "date_precision": "day",
                "licence": "CC0",
                "doi": "10.5061/dryad.4p7g1",
            }
        )
    )


def load_akita(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="cp932")
    species = {"ツキノワグマ": "bear", "イノシシ": "boar", "ニホンジカ": "deer"}
    types = {"目撃": "sighting", "痕跡(食害)": "crop", "人身被害": "human_injury", "痕跡(その他)": "sign"}
    week = to_week_start(frame["目撃日時"])
    return _events(
        pd.DataFrame(
            {
                "source": "akita_kumadas",
                "region": "japan_akita",
                "cell_id": _cell_from_latlon(frame["x(緯度)"], frame["y(経度)"], 0.2),
                "latitude": frame["x(緯度)"],
                "longitude": frame["y(経度)"],
                "week_start": week,
                "species_group": frame["獣種"].map(species).fillna("other"),
                "event_type": frame["情報種別"].map(types).fillna("other"),
                "reporting_source": "government_report",
                "date_precision": "day",
                "licence": "CC BY 4.0",
                "doi": "",
            }
        )
    )


def load_parks_canada(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="latin-1")
    frame = frame.dropna(subset=["Latitude Public", "Longitude Public", "Incident Date"])
    week = to_week_start(frame["Incident Date"])
    area = frame["Protected Heritage Area"].astype(str).map(lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower())[:40])
    return _events(
        pd.DataFrame(
            {
                "source": "parks_canada",
                "region": "canada_parks",
                "cell_id": area,
                "latitude": frame["Latitude Public"],
                "longitude": frame["Longitude Public"],
                "week_start": week,
                "species_group": "mixed",
                "event_type": frame["Incident Type"].astype(str),
                "reporting_source": "park_report",
                "date_precision": "day",
                "licence": "Open Government Licence - Canada",
                "doi": "",
            }
        )
    )


def load_thailand(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="Detail")
    # Season codes only. These rows are not day-resolution labels.
    season_month = {"w": 1, "h": 7, "r": 10}
    month = frame["Season"].astype(str).str.lower().map(season_month).fillna(1)
    dates = pd.to_datetime({"year": frame["Year"].astype(int), "month": month.astype(int), "day": 15}, errors="coerce")
    return _events(
        pd.DataFrame(
            {
                "source": "thailand_hec",
                "region": "thailand",
                "cell_id": _cell_from_latlon(frame["y"], frame["x"], 0.5),
                "latitude": frame["y"],
                "longitude": frame["x"],
                "week_start": to_week_start(dates),
                "species_group": "elephant",
                "event_type": frame["HEC"].astype(str),
                "reporting_source": "media",
                "date_precision": "season",
                "licence": "CC BY 4.0",
                "doi": "10.17632/fgcxk9f5fw.1",
            }
        )
    )


def load_mudumu(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path)
    species = frame["Carnivores"].astype(str).str.lower()
    group = np.where(species.str.contains("leopard") | species.str.contains("lion"), "big_cat", "other")
    cell = frame["Conservancy"].astype(str).map(lambda s: "cons_" + re.sub(r"[^a-z0-9]+", "_", s.lower())[:40])
    out = _events(
        pd.DataFrame(
            {
                "source": "mudumu",
                "region": "namibia_mudumu",
                "cell_id": cell,
                "latitude": np.nan,
                "longitude": np.nan,
                "week_start": to_week_start(frame["Date"]),
                "species_group": group,
                "event_type": "livestock",
                "reporting_source": "event_book",
                "date_precision": "day",
                "licence": "CC BY 4.0",
                "doi": "10.17632/5yjrm3vkj9.1",
            }
        )
    )
    out["road_dist"] = frame["Road_Dist"].to_numpy()
    out["park_dist"] = frame["Park_Dist"].to_numpy()
    return out


def events_to_panel(events: pd.DataFrame, max_cells: int = 80) -> pd.DataFrame:
    """Binary cell-week panel with lagged reported-event features. Weather is left missing."""
    counts = events.groupby(["cell_id", "week_start"], as_index=False).size().rename(columns={"size": "n_events"})
    if counts["cell_id"].nunique() > max_cells:
        top = counts.groupby("cell_id")["n_events"].sum().sort_values(ascending=False).head(max_cells).index
        counts = counts[counts["cell_id"].isin(top)]
        events = events[events["cell_id"].isin(top)]
    weeks = pd.date_range(counts["week_start"].min(), counts["week_start"].max(), freq="7D")
    cells = sorted(counts["cell_id"].unique())
    panel = pd.MultiIndex.from_product([cells, weeks], names=["cell_id", "week_start"]).to_frame(index=False)
    panel = panel.merge(counts, on=["cell_id", "week_start"], how="left")
    panel["n_events"] = panel["n_events"].fillna(0)
    panel["y"] = (panel["n_events"] > 0).astype(int)
    static = events.groupby("cell_id", as_index=False).agg(
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
        region=("region", "first"),
        species_group=("species_group", "first"),
        reporting_source=("reporting_source", "first"),
    )
    if "road_dist" in events.columns:
        static = static.merge(events.groupby("cell_id", as_index=False)["road_dist"].mean(), on="cell_id", how="left")
    panel = panel.merge(static, on="cell_id", how="left")
    panel = panel.sort_values(["cell_id", "week_start"])
    built = []
    for _, sub in panel.groupby("cell_id", sort=False):
        sub = sub.sort_values("week_start").copy()
        y = sub["y"].astype(float)
        sub["hist_y_lag1"] = y.shift(1)
        sub["hist_y_roll4"] = y.shift(1).rolling(4, min_periods=4).mean()
        sub["hist_y_roll12"] = y.shift(1).rolling(12, min_periods=4).mean()
        vals = y.to_numpy()
        decay_w = np.exp(-np.arange(1, 13) / 3.0)
        decayed = np.full(len(sub), np.nan)
        for i in range(len(sub)):
            if i < 4:
                continue
            window = vals[max(0, i - 12) : i][::-1]
            w = decay_w[: len(window)]
            decayed[i] = float(np.dot(window, w) / w.sum())
        sub["hist_y_decay"] = decayed
        built.append(sub)
    panel = pd.concat(built, ignore_index=True)
    neighbors = {}
    # Name-based cells have no grid neighbours; coordinate cells do.
    from src.halo.simulator_v2 import grid_neighbors

    neighbors = grid_neighbors(sorted(panel["cell_id"].astype(str).unique()))
    lookup = {(c, pd.Timestamp(w)): v for c, w, v in zip(panel["cell_id"], pd.to_datetime(panel["week_start"]), panel["hist_y_decay"])}
    nbr = []
    for cell, week in zip(panel["cell_id"], pd.to_datetime(panel["week_start"])):
        vals = [lookup[(nb, pd.Timestamp(week))] for nb in neighbors.get(str(cell), []) if (nb, pd.Timestamp(week)) in lookup]
        finite = [v for v in vals if np.isfinite(v)]
        nbr.append(float(np.mean(finite)) if finite else 0.0)
    panel["nbr_hist_decay"] = nbr
    woy = pd.to_datetime(panel["week_start"]).dt.isocalendar().week.to_numpy().astype(float)
    panel["week_sin"] = np.sin(2 * np.pi * woy / 53.0)
    panel["week_cos"] = np.cos(2 * np.pi * woy / 53.0)
    panel["sp_lat"] = panel["latitude"]
    panel["sp_lon"] = panel["longitude"]
    panel["sp_elevation_m"] = np.nan
    panel["sp_dist_populated_km"] = panel["road_dist"] if "road_dist" in panel.columns else np.nan
    for col in ["rain_lag1", "t2m_lag1", "rh_lag1", "rain_roll8", "rain_roll26", "t2m_roll26", "wildlife_effort"]:
        panel[col] = np.nan
    panel["wildlife_observed"] = 0.0
    panel["label_is_synthetic"] = 0
    panel["label_note"] = "REAL"
    panel["z_true"] = np.nan
    panel["p_z"] = np.nan
    panel["p_y"] = np.nan
    panel["rho"] = np.nan
    panel = panel.loc[panel["hist_y_roll4"].notna()].reset_index(drop=True)
    panel["week_start"] = pd.to_datetime(panel["week_start"]).dt.strftime("%Y-%m-%d")
    return panel


def available_tracks(raw: Path | None = None) -> dict[str, pd.DataFrame]:
    raw = raw or (ROOT / "data" / "hwc_shift_raw")
    tracks = {}
    mapping = {
        "mudumalai": (ROOT / "data" / "casestudies" / "mudumalai_incidents.csv", load_mudumalai),
        "dudhwa": (ROOT / "data" / "casestudies" / "dudhwa_incidents.csv", load_dudhwa),
        "karnataka_leopard": (raw / "karnataka_leopard.zip", load_karnataka),
        "akita": (raw / "akita.csv", load_akita),
        "parks_canada": (raw / "parks_canada_incidents.csv", load_parks_canada),
        "thailand_hec": (raw / "thailand_hec.xlsx", load_thailand),
        "mudumu": (raw / "carnivore_attack_incidents.xlsx", load_mudumu),
    }
    for name, (path, loader) in mapping.items():
        if path.exists():
            try:
                tracks[name] = loader(path)
            except Exception as exc:
                print("skip track", name, "failed to load", path, exc)
    return tracks

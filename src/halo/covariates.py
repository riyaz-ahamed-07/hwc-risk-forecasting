"""Attach NASA POWER lags to a real-label panel when cell coordinates exist.

GBIF species counts are requested only when the occurrence API reports a small
count. A failed request leaves the wildlife mask at zero and is recorded.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.acquire import ELEVATION_API, GBIF_SEARCH, POWER_POINT, fetch_json
from src.data.grid import to_week_start

# Usage keys confirmed against the GBIF species API in the earlier data pull.
# Additional names are resolved at runtime through /species/match and cached.
_KNOWN_TAXA = {
    "elephant": 5219461,
    "leopard": 5219436,
    "tiger": 5219416,
    "boar": 7705930,
}


def _power_one(lat: float, lon: float, start: str, end: str, cache: Path) -> pd.DataFrame | None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
    else:
        query = {
            "parameters": "T2M,PRECTOTCORR,RH2M,WS2M",
            "community": "AG",
            "longitude": f"{lon:.4f}",
            "latitude": f"{lat:.4f}",
            "start": start,
            "end": end,
            "format": "JSON",
            "time-standard": "UTC",
        }
        try:
            payload = fetch_json(POWER_POINT + "?" + urllib.parse.urlencode(query), timeout=180)
        except Exception:
            return None
        payload["_fetched_at_utc"] = datetime.now(timezone.utc).isoformat()
        cache.write_text(json.dumps(payload), encoding="utf-8")
        time.sleep(0.2)
    parameter = payload.get("properties", {}).get("parameter", {})
    if "T2M" not in parameter:
        return None
    fill = float(payload.get("header", {}).get("fill_value", -999.0))
    dates = sorted(parameter["T2M"])
    daily = pd.DataFrame({"date": pd.to_datetime(dates, format="%Y%m%d")})
    for src, col in (("T2M", "t2m"), ("PRECTOTCORR", "rain"), ("RH2M", "rh"), ("WS2M", "ws")):
        values = np.array([parameter[src][d] for d in dates], dtype=float)
        values[values == fill] = np.nan
        daily[col] = values
    daily["week_start"] = to_week_start(daily["date"])
    weekly = daily.groupby("week_start", as_index=False).agg(
        t2m_mean=("t2m", "mean"),
        rain_sum=("rain", lambda s: float(s.sum(min_count=1))),
        rh_mean=("rh", "mean"),
    )
    return weekly


def attach_power(panel: pd.DataFrame, cache_dir: Path, max_cells: int = 40) -> tuple[pd.DataFrame, dict]:
    out = panel.copy()
    info = {"cells_requested": 0, "cells_with_weather": 0, "skipped": ""}
    if "latitude" not in out.columns or out["latitude"].isna().all():
        info["skipped"] = "no coordinates"
        return out, info
    centres = (
        out.groupby("cell_id", as_index=False)
        .agg(latitude=("latitude", "mean"), longitude=("longitude", "mean"), n=("y", "sum"))
        .sort_values("n", ascending=False)
        .head(max_cells)
    )
    start = pd.to_datetime(out["week_start"]).min().strftime("%Y%m%d")
    end = pd.to_datetime(out["week_start"]).max().strftime("%Y%m%d")
    frames = []
    for row in centres.itertuples(index=False):
        if not np.isfinite(row.latitude) or not np.isfinite(row.longitude):
            continue
        info["cells_requested"] += 1
        weekly = _power_one(float(row.latitude), float(row.longitude), start, end, cache_dir / f"{row.cell_id}.json")
        if weekly is None:
            continue
        weekly["cell_id"] = row.cell_id
        frames.append(weekly)
        info["cells_with_weather"] += 1
    if not frames:
        info["skipped"] = "power requests failed"
        return out, info
    weather = pd.concat(frames, ignore_index=True)
    weather["week_start"] = pd.to_datetime(weather["week_start"])
    built = []
    for cell, sub in weather.groupby("cell_id", sort=False):
        sub = sub.sort_values("week_start").copy()
        sub["rain_lag1"] = sub["rain_sum"].shift(1)
        sub["t2m_lag1"] = sub["t2m_mean"].shift(1)
        sub["rh_lag1"] = sub["rh_mean"].shift(1)
        sub["rain_roll8"] = sub["rain_sum"].shift(1).rolling(8, min_periods=4).mean()
        sub["rain_roll26"] = sub["rain_sum"].shift(1).rolling(26, min_periods=8).mean()
        sub["t2m_roll26"] = sub["t2m_mean"].shift(1).rolling(26, min_periods=8).mean()
        built.append(sub)
    lagged = pd.concat(built, ignore_index=True)
    lagged["week_start"] = pd.to_datetime(lagged["week_start"]).dt.strftime("%Y-%m-%d")
    out["week_start"] = pd.to_datetime(out["week_start"]).dt.strftime("%Y-%m-%d")
    keep = ["cell_id", "week_start", "rain_lag1", "t2m_lag1", "rh_lag1", "rain_roll8", "rain_roll26", "t2m_roll26"]
    out = out.drop(columns=[c for c in keep if c in out.columns and c not in ("cell_id", "week_start")], errors="ignore")
    out = out.merge(lagged[keep], on=["cell_id", "week_start"], how="left")
    return out, info


def _taxon_key(name: str, cache: Path) -> int | None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if name in _KNOWN_TAXA:
        return _KNOWN_TAXA[name]
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        return int(payload["usageKey"]) if payload.get("usageKey") else None
    try:
        payload = fetch_json("https://api.gbif.org/v1/species/match?name=" + urllib.parse.quote(name), timeout=60)
    except Exception:
        return None
    cache.write_text(json.dumps({"name": name, "usageKey": payload.get("usageKey"), "matchType": payload.get("matchType")}), encoding="utf-8")
    key = payload.get("usageKey")
    return int(key) if key else None


def _taxa_for_box(lat: np.ndarray, lon: np.ndarray) -> dict[str, str]:
    mid_lat = float(np.nanmean(lat))
    mid_lon = float(np.nanmean(lon))
    if 8 <= mid_lat <= 35 and 70 <= mid_lon <= 98:
        return {"elephant": "Elephas maximus", "leopard": "Panthera pardus", "tiger": "Panthera tigris", "boar": "Sus scrofa"}
    if 30 <= mid_lat <= 45 and 130 <= mid_lon <= 150:
        return {"bear": "Ursus thibetanus", "boar": "Sus scrofa"}
    return {}


def attach_gbif(panel: pd.DataFrame, cache_dir: Path, max_records: int = 2000) -> tuple[pd.DataFrame, dict]:
    """Lagged GBIF counts for a small bounding box. A large box is left masked.

    ``wildlife_observed`` is 1 only when the query succeeded, including cells
    whose lagged count is zero. A failed or skipped query leaves the mask at 0.
    """
    out = panel.copy()
    info = {"queried": False, "records": 0, "skipped": ""}
    if "latitude" not in out.columns or out["latitude"].isna().all():
        info["skipped"] = "no coordinates"
        return out, info
    lat = out["latitude"].to_numpy(dtype=float)
    lon = out["longitude"].to_numpy(dtype=float)
    finite = np.isfinite(lat) & np.isfinite(lon)
    if finite.sum() == 0:
        info["skipped"] = "no coordinates"
        return out, info
    span = (float(np.nanmax(lat) - np.nanmin(lat)) + 0.5) * (float(np.nanmax(lon) - np.nanmin(lon)) + 0.5)
    names = _taxa_for_box(lat[finite], lon[finite])
    if not names:
        info["skipped"] = "no taxon list for this bbox"
        return out, info
    if span > 12:
        info["skipped"] = f"bbox span {span:.1f} is too large for an occurrence pull"
        return out, info
    west, south = float(np.nanmin(lon)), float(np.nanmin(lat))
    east, north = float(np.nanmax(lon)), float(np.nanmax(lat))
    start = pd.to_datetime(out["week_start"]).min().strftime("%Y-%m-%d")
    end = pd.to_datetime(out["week_start"]).max().strftime("%Y-%m-%d")
    wkt = f"POLYGON(({west:.4f} {south:.4f},{east:.4f} {south:.4f},{east:.4f} {north:.4f},{west:.4f} {north:.4f},{west:.4f} {south:.4f}))"
    records = []
    skipped = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for code, scientific in names.items():
        key = _taxon_key(scientific, cache_dir / f"taxon_{code}.json")
        if key is None:
            skipped.append(f"could not resolve {scientific}")
            continue
        cache = cache_dir / f"gbif_{code}.json"
        if cache.exists():
            payload = json.loads(cache.read_text(encoding="utf-8"))
        else:
            try:
                page = fetch_json(
                    GBIF_SEARCH + "?" + urllib.parse.urlencode({
                        "taxonKey": key,
                        "geometry": wkt,
                        "hasCoordinate": "true",
                        "eventDate": f"{start},{end}",
                        "limit": 0,
                    }),
                    timeout=90,
                )
            except Exception:
                skipped.append(f"{scientific} count request failed")
                continue
            count = int(page.get("count") or 0)
            if count > max_records:
                skipped.append(f"{scientific} count {count} exceeds {max_records}")
                continue
            got = []
            offset = 0
            failed = False
            while offset < count:
                try:
                    batch = fetch_json(
                        GBIF_SEARCH + "?" + urllib.parse.urlencode({
                            "taxonKey": key,
                            "geometry": wkt,
                            "hasCoordinate": "true",
                            "eventDate": f"{start},{end}",
                            "limit": 300,
                            "offset": offset,
                        }),
                        timeout=90,
                    )
                except Exception:
                    failed = True
                    break
                rows = batch.get("results") or []
                got.extend(rows)
                if batch.get("endOfRecords", True) or not rows:
                    break
                offset += len(rows)
                time.sleep(0.2)
            if failed:
                skipped.append(f"{scientific} page request failed")
                continue
            payload = {"usageKey": key, "scientificName": scientific, "api_count": count, "records": [
                {"decimalLatitude": r.get("decimalLatitude"), "decimalLongitude": r.get("decimalLongitude"), "eventDate": r.get("eventDate")}
                for r in got
            ]}
            cache.write_text(json.dumps(payload), encoding="utf-8")
        records.extend(payload.get("records") or [])
    info["skipped"] = "; ".join(skipped)
    if not records and skipped:
        return out, info
    info["queried"] = True
    info["records"] = len(records)
    counts = {}
    for row in records:
        if row.get("decimalLatitude") is None or not row.get("eventDate"):
            continue
        week = to_week_start(pd.Series([row["eventDate"]])).iloc[0]
        cell = _cell_id(float(row["decimalLatitude"]), float(row["decimalLongitude"]), out)
        if cell is None:
            continue
        counts[(cell, pd.Timestamp(week).strftime("%Y-%m-%d"))] = counts.get((cell, pd.Timestamp(week).strftime("%Y-%m-%d")), 0) + 1
    out["week_start"] = pd.to_datetime(out["week_start"]).dt.strftime("%Y-%m-%d")
    same_week = [counts.get((str(c), w), 0) for c, w in zip(out["cell_id"].astype(str), out["week_start"])]
    effort = []
    by_cell: dict[str, list] = {}
    for cell, week, n in zip(out["cell_id"].astype(str), out["week_start"], same_week):
        by_cell.setdefault(cell, []).append((week, n))
    lagged = {}
    for cell, pairs in by_cell.items():
        pairs = sorted(pairs)
        prev = 0
        for week, n in pairs:
            lagged[(cell, week)] = prev
            prev = n
    out["wildlife_effort"] = [float(lagged.get((str(c), w), 0.0)) for c, w in zip(out["cell_id"].astype(str), out["week_start"])]
    out["wildlife_observed"] = 1.0
    return out, info


def _cell_id(lat: float, lon: float, panel: pd.DataFrame) -> str | None:
    """Match a point to the nearest panel cell within 0.35 degrees."""
    cells = panel.groupby("cell_id", as_index=False).agg(latitude=("latitude", "mean"), longitude=("longitude", "mean"))
    dlat = cells["latitude"].to_numpy(dtype=float) - lat
    dlon = cells["longitude"].to_numpy(dtype=float) - lon
    dist = np.hypot(dlat, dlon)
    if not np.isfinite(dist).any() or float(np.nanmin(dist)) > 0.35:
        return None
    return str(cells.iloc[int(np.nanargmin(dist))]["cell_id"])


def attach_elevation(panel: pd.DataFrame, cache: Path) -> tuple[pd.DataFrame, dict]:
    out = panel.copy()
    info = {"cells": 0, "skipped": ""}
    if "latitude" not in out.columns or out["latitude"].isna().all():
        info["skipped"] = "no coordinates"
        return out, info
    centres = out.groupby("cell_id", as_index=False).agg(latitude=("latitude", "mean"), longitude=("longitude", "mean"))
    centres = centres[np.isfinite(centres["latitude"]) & np.isfinite(centres["longitude"])]
    if centres.empty:
        info["skipped"] = "no coordinates"
        return out, info
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
    else:
        elevations = []
        for start in range(0, len(centres), 80):
            chunk = centres.iloc[start : start + 80]
            query = {
                "latitude": ",".join(f"{v:.4f}" for v in chunk["latitude"]),
                "longitude": ",".join(f"{v:.4f}" for v in chunk["longitude"]),
            }
            try:
                page = fetch_json(ELEVATION_API + "?" + urllib.parse.urlencode(query), timeout=60)
            except Exception:
                info["skipped"] = "elevation request failed"
                return out, info
            if "elevation" not in page:
                info["skipped"] = "elevation response had no values"
                return out, info
            elevations.extend(page["elevation"])
        payload = {"cell_id": centres["cell_id"].astype(str).tolist(), "elevation_m": elevations}
        cache.write_text(json.dumps(payload), encoding="utf-8")
    elev = dict(zip(payload["cell_id"], payload["elevation_m"]))
    out["sp_elevation_m"] = out["cell_id"].astype(str).map(elev)
    info["cells"] = int(out["sp_elevation_m"].notna().sum() > 0 and out["cell_id"].nunique())
    return out, info

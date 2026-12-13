"""Download GBIF occurrences, NASA POWER weather, elevation, and populated places.

Raw responses are cached under data/raw. Provenance (URL, query, fetch time, licence)
is written to data/raw/manifest.json and later copied into the processed bundle.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT
from src.data.grid import GridSpec, haversine_km, study_week_starts, to_week_start

UA = "hwc-risk-forecasting/0.3 (college mini-project; Saveetha Engineering College; AIML)"
GBIF_SEARCH = "https://api.gbif.org/v1/occurrence/search"
POWER_POINT = "https://power.larc.nasa.gov/api/temporal/daily/point"
ELEVATION_API = "https://api.open-meteo.com/v1/elevation"
PLACES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "v5.1.2/geojson/ne_50m_populated_places_simple.geojson"
)
KEEP_BASIS = {
    "HUMAN_OBSERVATION",
    "OBSERVATION",
    "MACHINE_OBSERVATION",
    "OCCURRENCE",
    "MATERIAL_SAMPLE",
}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fetch_json(url: str, timeout: int = 120, retries: int = 4) -> dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": UA, "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to fetch {url[:180]}: {last}")


def geometry_wkt(grid: GridSpec) -> str:
    return (
        f"POLYGON(({grid.lon_min} {grid.lat_min}, {grid.lon_max} {grid.lat_min}, "
        f"{grid.lon_max} {grid.lat_max}, {grid.lon_min} {grid.lat_max}, "
        f"{grid.lon_min} {grid.lat_min}))"
    )


def _raw_dir() -> Path:
    path = ROOT / "data" / "raw"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_manifest(raw: Path) -> dict:
    path = raw / "manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"fetched_at_utc": _now(), "sources": {}}


def _save_manifest(raw: Path, manifest: dict) -> None:
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def download_gbif(cfg: dict, raw: Path | None = None) -> pd.DataFrame:
    raw = raw or _raw_dir()
    grid = GridSpec.from_config(cfg)
    wkt = geometry_wkt(grid)
    weeks = study_week_starts(cfg["study"]["date_start"], cfg["study"]["date_end"])
    window_start = pd.Timestamp(weeks[0])
    window_end = pd.Timestamp(weeks[-1]) + pd.Timedelta(days=6)
    event_date = f"{cfg['study']['date_start']},{cfg['study']['date_end']}"
    rows: list[dict] = []
    per_species = []
    manifest = _load_manifest(raw)
    for spec in cfg["species"]:
        code = spec["code"]
        cache = raw / f"gbif_{code}.json"
        query = {
            "taxonKey": int(spec["gbif_taxon_key"]),
            "geometry": wkt,
            "hasCoordinate": "true",
            "hasGeospatialIssue": "false",
            "eventDate": event_date,
            "limit": 300,
        }
        if cache.exists():
            payload = json.loads(cache.read_text(encoding="utf-8"))
            print(f"GBIF {code}: using cache {cache.name} ({len(payload['records'])} records)")
        else:
            records = []
            offset = 0
            api_count = None
            while True:
                query["offset"] = offset
                url = GBIF_SEARCH + "?" + urllib.parse.urlencode(query)
                page = fetch_json(url)
                api_count = page.get("count")
                batch = page.get("results") or []
                records.extend(batch)
                print(f"GBIF {code}: offset {offset} got {len(batch)} / count {api_count}")
                if page.get("endOfRecords", True) or not batch:
                    break
                offset += len(batch)
                time.sleep(0.2)
            payload = {
                "queried_at_utc": _now(),
                "url": GBIF_SEARCH,
                "query": {k: v for k, v in query.items() if k != "offset"},
                "api_count": api_count,
                "records": records,
            }
            cache.write_text(json.dumps(payload), encoding="utf-8")
        kept = 0
        dropped_basis = 0
        dropped_date = 0
        dropped_country = 0
        for rec in payload["records"]:
            basis = rec.get("basisOfRecord")
            if basis not in KEEP_BASIS:
                dropped_basis += 1
                continue
            country = rec.get("countryCode")
            if country not in (None, "IN"):
                dropped_country += 1
                continue
            day = rec.get("eventDate")
            if not isinstance(day, str) or len(day) < 10:
                dropped_date += 1
                continue
            try:
                stamp = pd.Timestamp(day[:10])
            except (ValueError, pd.errors.ParserError):
                dropped_date += 1
                continue
            if stamp < window_start or stamp > window_end:
                dropped_date += 1
                continue
            lat = rec.get("decimalLatitude")
            lon = rec.get("decimalLongitude")
            if lat is None or lon is None:
                continue
            rows.append(
                {
                    "gbif_key": rec.get("key"),
                    "species_code": code,
                    "scientific_name": spec["scientific_name"],
                    "event_date": stamp.strftime("%Y-%m-%d"),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "license": rec.get("license"),
                    "dataset_key": rec.get("datasetKey"),
                    "basis_of_record": basis,
                }
            )
            kept += 1
        per_species.append(
            {
                "code": code,
                "scientific_name": spec["scientific_name"],
                "gbif_taxon_key": int(spec["gbif_taxon_key"]),
                "api_count": payload.get("api_count"),
                "downloaded": len(payload["records"]),
                "retained": kept,
                "dropped_basis_of_record": dropped_basis,
                "dropped_incomplete_or_out_of_week_range": dropped_date,
                "dropped_country": dropped_country,
                "query": payload.get("query"),
                "queried_at_utc": payload.get("queried_at_utc"),
            }
        )
    columns = [
        "gbif_key",
        "species_code",
        "scientific_name",
        "event_date",
        "latitude",
        "longitude",
        "license",
        "dataset_key",
        "basis_of_record",
    ]
    occ = pd.DataFrame(rows, columns=columns)
    if occ.empty and not bool(cfg["study"].get("allow_empty_occurrences", False)):
        raise RuntimeError("GBIF download retained zero occurrences")
    if occ.empty:
        print("GBIF retained zero occurrences; continuing with empty wildlife counts")
    before = len(occ)
    occ = occ.drop_duplicates("gbif_key")
    licences: dict[str, int] = {}
    for lic, n in occ["license"].fillna("unspecified").value_counts().items():
        licences[str(lic)] = int(n)
    dataset_keys = sorted({str(k) for k in occ["dataset_key"].dropna().unique()})
    manifest["sources"]["gbif"] = {
        "name": "GBIF Occurrence Search API",
        "url": GBIF_SEARCH,
        "terms_url": "https://www.gbif.org/terms",
        "citation_note": (
            "Records were retrieved from the GBIF occurrence search API. "
            "This is not a DOI-registered GBIF download. Each record keeps the "
            "licence chosen by its publisher (see licence_histogram). "
            "Cite GBIF and the contributing dataset keys."
        ),
        "geometry_wkt": wkt,
        "event_date_query": event_date,
        "complete_weeks": {
            "first_monday": str(window_start.date()),
            "last_sunday": str(window_end.date()),
        },
        "per_species": per_species,
        "rows_before_dedup": before,
        "rows_retained": int(len(occ)),
        "licence_histogram": licences,
        "dataset_keys": dataset_keys,
        "basis_of_record_kept": sorted(KEEP_BASIS),
    }
    _save_manifest(raw, manifest)
    occ.to_csv(raw / "gbif_occurrences.csv", index=False)
    print(f"GBIF retained {len(occ)} occurrences after filters")
    return occ


def occurrences_to_cells(occ: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells with enough occurrences on or before the eligibility date."""
    grid = GridSpec.from_config(cfg)
    lat_i, lon_i, valid = grid.cell_index(occ["latitude"].to_numpy(), occ["longitude"].to_numpy())
    inside = occ.loc[valid].copy()
    inside["lat_i"] = lat_i[valid]
    inside["lon_i"] = lon_i[valid]
    inside["cell_id"] = [
        grid.cell_id(a, b) for a, b in zip(inside["lat_i"], inside["lon_i"])
    ]
    inside["event_date"] = pd.to_datetime(inside["event_date"])
    cutoff = pd.Timestamp(cfg["study"]["cell_eligibility_end"])
    eligible_ids = set(inside.loc[inside["event_date"] <= cutoff, "cell_id"].unique())
    fallback = False
    min_cells = int(cfg["study"]["min_cells"])
    if len(eligible_ids) < min_cells:
        eligible_ids = set(inside["cell_id"].unique())
        fallback = True
        print(
            f"Cell eligibility on or before {cutoff.date()} yielded "
            f"< {min_cells} cells; using every cell with a retained occurrence."
        )
    if len(eligible_ids) < 2:
        raise RuntimeError(
            f"Only {len(eligible_ids)} occupied cells. Widen study.lat/lon bounds."
        )
    rows = []
    for cell_id, sub in inside[inside["cell_id"].isin(eligible_ids)].groupby("cell_id"):
        lat_idx = int(sub["lat_i"].iloc[0])
        lon_idx = int(sub["lon_i"].iloc[0])
        lat, lon = grid.center(lat_idx, lon_idx)
        rows.append(
            {
                "cell_id": cell_id,
                "lat_i": lat_idx,
                "lon_i": lon_idx,
                "sp_lat": lat,
                "sp_lon": lon,
                "n_occurrences": int(len(sub)),
            }
        )
    cells = pd.DataFrame(rows).sort_values("cell_id").reset_index(drop=True)
    cells.attrs["eligibility_fallback"] = fallback
    cells.attrs["eligibility_end"] = str(cutoff.date())
    return cells, inside


def download_power(cells: pd.DataFrame, cfg: dict, raw: Path | None = None) -> None:
    raw = raw or _raw_dir()
    power_dir = raw / "power"
    power_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(cfg["study"]["date_start"]).strftime("%Y%m%d")
    end = pd.Timestamp(cfg["study"]["date_end"]).strftime("%Y%m%d")
    parameters = ["T2M", "PRECTOTCORR", "RH2M", "WS2M"]
    versions = set()
    for row in cells.itertuples(index=False):
        cache = power_dir / f"{row.cell_id}.json"
        if cache.exists():
            header = json.loads(cache.read_text(encoding="utf-8")).get("header", {})
            versions.add(str(header.get("api", {}).get("version")))
            continue
        query = {
            "parameters": ",".join(parameters),
            "community": "AG",
            "longitude": f"{row.sp_lon:.4f}",
            "latitude": f"{row.sp_lat:.4f}",
            "start": start,
            "end": end,
            "format": "JSON",
            "time-standard": "UTC",
        }
        url = POWER_POINT + "?" + urllib.parse.urlencode(query)
        payload = fetch_json(url, timeout=180)
        payload["_query"] = query
        payload["_fetched_at_utc"] = _now()
        cache.write_text(json.dumps(payload), encoding="utf-8")
        versions.add(str(payload.get("header", {}).get("api", {}).get("version")))
        print(f"POWER {row.cell_id} ({row.sp_lat:.2f}, {row.sp_lon:.2f})")
        time.sleep(0.25)
    manifest = _load_manifest(raw)
    manifest["sources"]["nasa_power"] = {
        "name": "NASA POWER Daily Point API",
        "url": POWER_POINT,
        "docs": "https://power.larc.nasa.gov/docs/services/api/temporal/daily/",
        "referencing": "https://power.larc.nasa.gov/docs/referencing/",
        "parameters": parameters,
        "community": "AG",
        "time_standard": "UTC",
        "start": start,
        "end": end,
        "n_cells": int(len(cells)),
        "api_versions": sorted(v for v in versions if v and v != "None"),
        "licence": "CC BY 4.0",
        "licence_note": (
            "NASA POWER documents the dataset as CC BY 4.0 and asks users to cite the project."
        ),
        "reference": (
            "The data was obtained from National Aeronautics and Space Administration (NASA) "
            "Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project "
            "funded through the NASA Earth Science Division."
        ),
        "queried_at_utc": _now(),
    }
    _save_manifest(raw, manifest)


def load_power_weekly(cells: pd.DataFrame, raw: Path | None = None) -> pd.DataFrame:
    raw = raw or _raw_dir()
    frames = []
    for cell_id in cells["cell_id"]:
        payload = json.loads((raw / "power" / f"{cell_id}.json").read_text(encoding="utf-8"))
        fill = float(payload.get("header", {}).get("fill_value", -999.0))
        parameter = payload["properties"]["parameter"]
        dates = sorted(parameter["T2M"].keys())
        daily = pd.DataFrame({"date": pd.to_datetime(dates, format="%Y%m%d")})
        for name, col in (
            ("T2M", "t2m"),
            ("PRECTOTCORR", "rain"),
            ("RH2M", "rh"),
            ("WS2M", "ws"),
        ):
            values = np.array([parameter[name][d] for d in dates], dtype=float)
            values[values == fill] = np.nan
            daily[col] = values
        daily["cell_id"] = cell_id
        daily["week_start"] = to_week_start(daily["date"])
        weekly = daily.groupby("week_start", as_index=False).agg(
            t2m_mean=("t2m", "mean"),
            rain_sum=("rain", lambda s: float(s.sum(min_count=1))),
            rh_mean=("rh", "mean"),
            ws_mean=("ws", "mean"),
        )
        weekly["cell_id"] = cell_id
        frames.append(weekly)
    return pd.concat(frames, ignore_index=True)


def download_elevation(cells: pd.DataFrame, raw: Path | None = None) -> pd.DataFrame:
    raw = raw or _raw_dir()
    cache = raw / "elevation.json"
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
    else:
        elevations: list[float] = []
        fetched_at = _now()
        for start in range(0, len(cells), 80):
            chunk = cells.iloc[start : start + 80]
            query = {
                "latitude": ",".join(f"{v:.4f}" for v in chunk["sp_lat"]),
                "longitude": ",".join(f"{v:.4f}" for v in chunk["sp_lon"]),
            }
            url = ELEVATION_API + "?" + urllib.parse.urlencode(query)
            page = fetch_json(url)
            if "elevation" not in page:
                raise RuntimeError(f"Open-Meteo elevation error: {page}")
            elevations.extend(page["elevation"])
            time.sleep(0.2)
        payload = {
            "fetched_at_utc": fetched_at,
            "url": ELEVATION_API,
            "cell_id": cells["cell_id"].tolist(),
            "elevation_m": elevations,
        }
        cache.write_text(json.dumps(payload), encoding="utf-8")
    if payload["cell_id"] != cells["cell_id"].tolist():
        cache = raw / "elevation.json"
        if cache.exists():
            cache.unlink()
        return download_elevation(cells, raw)
    out = cells.copy()
    out["sp_elevation_m"] = payload["elevation_m"]
    manifest = _load_manifest(raw)
    manifest["sources"]["elevation"] = {
        "name": "Open-Meteo Elevation API",
        "url": ELEVATION_API,
        "docs": "https://open-meteo.com/en/docs/elevation-api",
        "dem": "Copernicus DEM 2021 GLO-90",
        "doi": "10.5270/ESA-c5d3d65",
        "attribution": (
            "Elevation was retrieved from the Open-Meteo Elevation API, "
            "which serves the Copernicus DEM GLO-90. Cite Copernicus DEM "
            "(DOI 10.5270/ESA-c5d3d65) and Open-Meteo."
        ),
        "n_cells": int(len(cells)),
        "queried_at_utc": payload.get("fetched_at_utc"),
    }
    _save_manifest(raw, manifest)
    return out


def download_places(cfg: dict, raw: Path | None = None) -> pd.DataFrame:
    raw = raw or _raw_dir()
    cache = raw / "ne_50m_populated_places_simple.geojson"
    if not cache.exists():
        req = urllib.request.Request(PLACES_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as response:
            cache.write_bytes(response.read())
        print(f"Natural Earth places saved ({cache.stat().st_size} bytes)")
    payload = json.loads(cache.read_text(encoding="utf-8"))
    grid = GridSpec.from_config(cfg)
    pad = 2.0
    places = []
    for feature in payload.get("features", []):
        geom = feature.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        lon, lat = geom["coordinates"][:2]
        if not (
            grid.lat_min - pad <= lat <= grid.lat_max + pad
            and grid.lon_min - pad <= lon <= grid.lon_max + pad
        ):
            continue
        name = (feature.get("properties") or {}).get("name")
        places.append({"name": name, "latitude": float(lat), "longitude": float(lon)})
    if not places:
        raise RuntimeError("No Natural Earth populated places fell inside the expanded study box")
    places_df = pd.DataFrame(places)
    manifest = _load_manifest(raw)
    manifest["sources"]["populated_places"] = {
        "name": "Natural Earth 1:50m populated places",
        "url": PLACES_URL,
        "version": "v5.1.2",
        "terms_url": "https://www.naturalearthdata.com/about/terms-of-use/",
        "licence": "public domain",
        "licence_note": (
            "Natural Earth states that its raster and vector data are in the public domain. "
            "Optional credit: Made with Natural Earth."
        ),
        "n_places_in_buffer": int(len(places_df)),
        "buffer_deg": pad,
        "queried_at_utc": _now(),
    }
    _save_manifest(raw, manifest)
    places_df.to_csv(raw / "populated_places_buffer.csv", index=False)
    return places_df


def attach_distance(cells: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    out = cells.copy()
    plat = places["latitude"].to_numpy(dtype=float)
    plon = places["longitude"].to_numpy(dtype=float)
    distances = []
    for row in out.itertuples(index=False):
        d = haversine_km(
            np.full(len(places), row.sp_lat),
            np.full(len(places), row.sp_lon),
            plat,
            plon,
        )
        distances.append(float(np.min(d)))
    out["sp_dist_populated_km"] = distances
    return out


def raw_dir_from(cfg: dict) -> Path:
    rel = cfg.get("paths", {}).get("raw_dir", "data/raw/main")
    path = ROOT / rel
    path.mkdir(parents=True, exist_ok=True)
    return path


def cells_from_incidents(cfg: dict) -> pd.DataFrame:
    """One row per grid cell that contains at least one real incident."""
    path = Path(cfg["labels"]["path"])
    if not path.is_absolute():
        path = ROOT / path
    incidents = pd.read_csv(path)
    if not {"latitude", "longitude"}.issubset(incidents.columns):
        raise ValueError("Incident file for cell_source=incidents needs latitude and longitude")
    grid = GridSpec.from_config(cfg)
    lat_i, lon_i, valid = grid.cell_index(
        incidents["latitude"].to_numpy(dtype=float),
        incidents["longitude"].to_numpy(dtype=float),
    )
    if int(np.sum(valid)) == 0:
        raise RuntimeError("No incidents fell inside the study grid")
    tmp = pd.DataFrame({"lat_i": lat_i[valid], "lon_i": lon_i[valid]})
    rows = []
    for (lat_idx, lon_idx), group in tmp.groupby(["lat_i", "lon_i"]):
        lat, lon = grid.center(int(lat_idx), int(lon_idx))
        rows.append(
            {
                "cell_id": grid.cell_id(int(lat_idx), int(lon_idx)),
                "lat_i": int(lat_idx),
                "lon_i": int(lon_idx),
                "sp_lat": lat,
                "sp_lon": lon,
                "n_occurrences": int(len(group)),
            }
        )
    cells = pd.DataFrame(rows).sort_values("cell_id").reset_index(drop=True)
    cells.attrs["eligibility_fallback"] = False
    cells.attrs["eligibility_end"] = "incident_cells"
    print(f"Incident cells: {len(cells)} from {int(valid.sum())} in-grid points")
    return cells


def download_all(cfg: dict) -> None:
    raw = raw_dir_from(cfg)
    download_gbif(cfg, raw)
    cell_source = str(cfg["study"].get("cell_source", "occurrences"))
    if cell_source == "incidents":
        cells = cells_from_incidents(cfg)
    elif cell_source == "occurrences":
        occ = pd.read_csv(raw / "gbif_occurrences.csv")
        cells, _inside = occurrences_to_cells(occ, cfg)
    else:
        raise ValueError("study.cell_source must be 'occurrences' or 'incidents'")
    fallback = bool(cells.attrs.get("eligibility_fallback", False))
    eligibility_end = cells.attrs.get("eligibility_end")
    print(f"Occupied cells: {len(cells)} (eligibility fallback={fallback})")
    download_power(cells, cfg, raw)
    cells = download_elevation(cells, raw)
    places = download_places(cfg, raw)
    cells = attach_distance(cells, places)
    cells.to_csv(raw / "cells.csv", index=False)
    manifest = _load_manifest(raw)
    manifest["cell_eligibility_fallback"] = fallback
    manifest["cell_eligibility_end"] = eligibility_end
    manifest["n_cells"] = int(len(cells))
    _save_manifest(raw, manifest)

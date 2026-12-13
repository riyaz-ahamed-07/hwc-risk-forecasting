"""Build the cell-week modeling table from cached raw downloads."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config
from src.data.acquire import load_power_weekly
from src.data.features import assemble_supervised_table
from src.data.grid import GridSpec, study_week_starts, to_week_start
from src.data.labels import load_label_source, synthetic_label_statement


def build_dataset(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    raw = ROOT / cfg["paths"]["raw_dir"]
    occ_path = raw / "gbif_occurrences.csv"
    cell_path = raw / "cells.csv"
    if not occ_path.exists() or not cell_path.exists():
        raise FileNotFoundError(
            "Raw cache missing. Run `python scripts/download_data.py` first."
        )
    occ = pd.read_csv(occ_path)
    cells = pd.read_csv(cell_path)
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    grid = GridSpec.from_config(cfg)
    species = [s["code"] for s in cfg["species"]]
    weeks = study_week_starts(cfg["study"]["date_start"], cfg["study"]["date_end"])

    lat_i, lon_i, valid = grid.cell_index(
        occ["latitude"].to_numpy(), occ["longitude"].to_numpy()
    )
    occ = occ.loc[valid].copy()
    occ["cell_id"] = [grid.cell_id(a, b) for a, b in zip(lat_i[valid], lon_i[valid])]
    occ = occ[occ["cell_id"].isin(set(cells["cell_id"]))].copy() if len(occ) else occ
    panel = pd.MultiIndex.from_product(
        [cells["cell_id"].tolist(), list(weeks)],
        names=["cell_id", "week_start"],
    ).to_frame(index=False)
    weather = load_power_weekly(cells, raw)
    weather["week_start"] = pd.to_datetime(weather["week_start"])
    panel["week_start"] = pd.to_datetime(panel["week_start"])
    panel = panel.merge(weather, on=["cell_id", "week_start"], how="left")
    if len(occ):
        occ["week_start"] = to_week_start(occ["event_date"])
        counts = (
            occ.groupby(["cell_id", "week_start", "species_code"]).size().unstack(fill_value=0)
        )
        for code in species:
            if code not in counts.columns:
                counts[code] = 0
        counts = counts[species].reset_index().rename(columns={code: f"n_{code}" for code in species})
        counts["week_start"] = pd.to_datetime(counts["week_start"])
        panel = panel.merge(counts, on=["cell_id", "week_start"], how="left")
    for code in species:
        col = f"n_{code}"
        if col not in panel.columns:
            panel[col] = 0.0
        else:
            panel[col] = panel[col].fillna(0.0)

    static = cells[
        ["cell_id", "sp_lat", "sp_lon", "sp_elevation_m", "sp_dist_populated_km"]
    ].copy()
    label_source = load_label_source(cfg, grid)
    lookback = int(cfg["window"]["lookback_weeks"])
    horizon = int(cfg["window"]["horizon_days"])
    if horizon != 7:
        raise ValueError("This pipeline forecasts one Monday-start week, so horizon_days must be 7")
    if str(cfg["window"]["week_start"]).lower() != "monday":
        raise ValueError("window.week_start must be monday")
    modeling, audit, schema = assemble_supervised_table(
        panel,
        static,
        label_source,
        lookback_weeks=lookback,
        hist_cap_weeks=int(cfg["window"]["hist_cap_weeks"]),
        species=species,
    )
    schema["grid"] = {
        "lat_min": grid.lat_min,
        "lat_max": grid.lat_max,
        "lon_min": grid.lon_min,
        "lon_max": grid.lon_max,
        "cell_deg": grid.cell_deg,
        "date_start": cfg["study"]["date_start"],
        "date_end": cfg["study"]["date_end"],
        "cell_eligibility_end": cfg["study"]["cell_eligibility_end"],
        "cell_eligibility_fallback": bool(manifest.get("cell_eligibility_fallback", False)),
    }
    schema["forecast_horizon_days"] = horizon
    if label_source.is_synthetic:
        rule = synthetic_label_statement(cfg["labels"]["simulator"])
    else:
        rule = (
            "REAL INCIDENT LABELS from "
            f"{cfg['labels']['path']}. These rows are incident indicators, not the simulator. "
            f"Unmatched incidents outside the grid: {getattr(label_source, 'unmatched', 0)}."
        )
    schema["label_rule"] = rule

    out = ROOT / cfg["paths"]["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    modeling.to_csv(out / "modeling_table.csv", index=False)
    audit.to_csv(out / "target_window_audit.csv", index=False)
    (out / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (out / "label_rule.txt").write_text(rule + "\n", encoding="utf-8")
    provenance = {
        "label_source": label_source.source_name,
        "label_is_synthetic": bool(label_source.is_synthetic),
        "label_rule": rule,
        "n_rows": schema["n_rows"],
        "n_cells": schema["n_cells"],
        "n_positive": schema["n_positive"],
        "positive_rate": schema["positive_rate"],
        "week_min": schema["week_min"],
        "week_max": schema["week_max"],
        "raw_manifest": manifest,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(
        f"Wrote {schema['n_rows']} rows, {schema['n_cells']} cells, "
        f"positive rate {schema['positive_rate']:.3f}, synthetic={schema['label_is_synthetic']}"
    )
    return out / "modeling_table.csv"


if __name__ == "__main__":
    build_dataset(load_config())

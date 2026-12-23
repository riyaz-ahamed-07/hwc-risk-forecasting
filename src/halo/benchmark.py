"""HWC-Shift v2 runner. Every number it writes comes from a model fit in this process."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import ROOT, load_config
from src.evaluation.alerts import precision_recall_at_k
from src.evaluation.calibration import expected_calibration_error, fit_temperature, probabilities_to_logits, sigmoid
from src.evaluation.metrics import brier_score, negative_log_likelihood
from src.halo.baselines import (
    FTTransformer,
    STGCNStyle,
    fit_lightgbm,
    fit_logistic,
    fit_xgboost,
    hotspot_scores,
    persistence_scores,
)
from src.halo.history import RICH_HISTORY_COLS, attach_rich_history
from src.halo.sources import available_tracks, events_to_panel
from src.halo.splits import assign_geographic, assign_temporal
from src.halo.train import RunningScaler, fit_halo, focal_bce
from src.halo.triage import choose_tau, miss_rate, triage

MODALITIES = [
    ["rain_lag1", "t2m_lag1", "rh_lag1", "rain_roll8", "rain_roll26", "t2m_roll26"],
    ["week_sin", "week_cos"],
    ["hist_y_lag1", "hist_y_roll4", "hist_y_roll12", "hist_y_decay", "nbr_hist_decay"],
    ["sp_lat", "sp_lon", "sp_elevation_m"],
    ["wildlife_observed", "wildlife_effort"],
]
REPORT_COLS = ["sp_dist_populated_km"]
TREE_COLS = [c for group in MODALITIES for c in group] + REPORT_COLS + RICH_HISTORY_COLS

FULL_FLAGS = {
    "use_stpp": True,
    "use_reporting": True,
    "use_mmoe": True,
    "use_moddrop": True,
    "use_graph": True,
    "use_dann": True,
    "use_aux": True,
    "use_focal": True,
    "use_aggregate": True,
}

ABLATIONS = {
    "full": {},
    "hand_features_short_window": {"short_window": True},
    "no_graph": {"use_graph": False},
    "no_stpp": {"use_stpp": False},
    "single_head": {"use_reporting": False},
    "no_moddrop": {"use_moddrop": False},
    "no_mmoe": {"use_mmoe": False},
    "no_aux": {"use_aux": False},
    "no_dann": {"use_dann": False},
    "no_aggregate": {"use_aggregate": False},
    "no_focal": {"use_focal": False},
    "no_conformal": {"no_conformal": True},
}


def _safe_auc(y, p) -> float:
    y = np.asarray(y).astype(int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _safe_ap(y, p) -> float:
    y = np.asarray(y).astype(int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def _metrics(y, p, weeks, k: int = 10, n_boot: int = 200, seed: int = 0) -> dict:
    point = {
        "roc_auc": _safe_auc(y, p),
        "pr_auc": _safe_ap(y, p),
        "brier": float(brier_score(y, p)) if len(y) else float("nan"),
        "ece": float(expected_calibration_error(y, p)) if len(y) else float("nan"),
        "nll": float(negative_log_likelihood(y, p)) if len(y) else float("nan"),
        "precision_at_10": precision_recall_at_k(y, p, k)["precision_at_k"] if len(y) else float("nan"),
        "recall_at_10": precision_recall_at_k(y, p, k)["recall_at_k"] if len(y) else float("nan"),
        "n": int(len(y)),
        "n_positive": int(np.sum(y)),
    }
    rng = np.random.default_rng(seed)
    unique = np.unique(weeks)
    boots = []
    for _ in range(n_boot):
        take = rng.choice(unique, size=len(unique), replace=True)
        parts_y, parts_p = [], []
        for week in take:
            mask = weeks == week
            parts_y.append(y[mask])
            parts_p.append(p[mask])
        yy = np.concatenate(parts_y)
        pp = np.concatenate(parts_p)
        if len(np.unique(yy)) < 2:
            continue
        boots.append(_safe_auc(yy, pp))
    if boots:
        point["roc_auc_ci_low"] = float(np.percentile(boots, 2.5))
        point["roc_auc_ci_high"] = float(np.percentile(boots, 97.5))
    else:
        point["roc_auc_ci_low"] = float("nan")
        point["roc_auc_ci_high"] = float("nan")
    return point


def _prepare_frame(frame: pd.DataFrame, short_window: bool = False) -> pd.DataFrame:
    out = frame.copy()
    if short_window:
        out["rain_roll26"] = np.nan
        out["t2m_roll26"] = np.nan
    if "sp_dist_populated_km" not in out.columns or out["sp_dist_populated_km"].isna().all():
        out["sp_dist_populated_km"] = 0.0
    out["sp_dist_populated_km"] = out["sp_dist_populated_km"].fillna(out["sp_dist_populated_km"].median())
    for col in ["sp_lat", "sp_lon", "sp_elevation_m"]:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = out[col].fillna(out[col].median() if out[col].notna().any() else 0.0)
    out = attach_rich_history(out)
    for col in RICH_HISTORY_COLS:
        if col not in out.columns:
            out[col] = 0.0
        if out[col].isna().any():
            fill = float(out[col].median()) if out[col].notna().any() else 0.0
            out[col] = out[col].fillna(fill)
    return out


def _tree_matrix(frame: pd.DataFrame, scaler: RunningScaler | None = None):
    x = frame[TREE_COLS].to_numpy(dtype=float)
    if scaler is None:
        scaler = RunningScaler().fit(x)
    return scaler.transform(x), scaler


def _fit_torch_baseline(kind: str, x_train, y_train, x_val, y_val, nbr_train, nbr_val, seed: int, epochs: int = 8):
    torch.manual_seed(seed)
    model = FTTransformer(x_train.shape[1]) if kind == "ft_transformer" else STGCNStyle(x_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train.astype(np.float32))
    xv = torch.from_numpy(x_val)
    yv = torch.from_numpy(y_val.astype(np.float32))
    nt = torch.from_numpy(nbr_train.astype(np.float32))
    nv = torch.from_numpy(nbr_val.astype(np.float32))
    best, best_loss, wait = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(xt) if kind == "ft_transformer" else model(xt, nt)
        loss = focal_bce(pred, yt, gamma=0.0)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = model(xv) if kind == "ft_transformer" else model(xv, nv)
            val_loss = float(focal_bce(val, yv, gamma=0.0).item()) if len(y_val) else float("inf")
        if val_loss < best_loss:
            best_loss = val_loss
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 2:
                break
    if best:
        model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        full_x = torch.from_numpy(np.vstack([x_train, x_val]))  # placeholder not used
        del full_x
    return model


def score_baselines(frame: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    train = frame["split"].to_numpy() == "train"
    x_all, _ = _tree_matrix(frame, RunningScaler().fit(frame.loc[train, TREE_COLS].to_numpy(dtype=float)))
    y_train = frame.loc[train, "y"].to_numpy(int)
    scores = {
        "persistence": persistence_scores(frame["hist_y_decay"].to_numpy()),
        "hotspot": hotspot_scores(frame["hist_y_decay"].to_numpy(), frame["nbr_hist_decay"].to_numpy()),
    }
    if len(np.unique(y_train)) < 2:
        return scores
    scores["logistic_regression"] = fit_logistic(x_all[train], y_train).predict_proba(x_all)[:, 1]
    scores["lightgbm"] = fit_lightgbm(x_all[train], y_train, seed).predict_proba(x_all)[:, 1]
    scores["xgboost"] = fit_xgboost(x_all[train], y_train, seed).predict_proba(x_all)[:, 1]
    return scores


def score_halo(frame: pd.DataFrame, seed: int, flags: dict, cfg: dict) -> dict[str, np.ndarray]:
    model_flags = {**FULL_FLAGS, **{k: v for k, v in flags.items() if k.startswith("use_")}}
    members_psi, members_p = [], []
    n_members = 1 if flags.get("single_member", False) else int(cfg["ensemble_members"])
    for member in range(n_members):
        _, _, pred = fit_halo(
            frame,
            MODALITIES,
            REPORT_COLS,
            epochs=int(cfg["epochs"]),
            patience=int(cfg["patience"]),
            lr=float(cfg["lr"]),
            seed=seed + 17 * member,
            flags=model_flags,
            region_col="region" if "region" in frame.columns else None,
        )
        members_psi.append(pred["psi"])
        members_p.append(pred["p_obs"])
    psi = np.mean(members_psi, axis=0)
    p_obs = np.mean(members_p, axis=0)
    uncertainty = np.std(members_psi, axis=0) if len(members_psi) > 1 else np.zeros(len(frame))
    return {"psi": psi, "p_obs": p_obs, "uncertainty": uncertainty}


def _record(rows, track, model, split, target, metrics, extra=None):
    row = {"track": track, "model": model, "split": split, "target": target, "label_note": "SIMULATED" if "sim" in track else "REAL"}
    row.update(metrics)
    if extra:
        row.update(extra)
    rows.append(row)


def evaluate_track(frame: pd.DataFrame, track: str, cfg: dict, rows: list, triage_rows: list, ablate: bool) -> None:
    frame = assign_temporal(_prepare_frame(frame))
    frame = assign_geographic(frame, seed=int(cfg.get("seed", 42)))
    test = frame["split"].to_numpy() == "test"
    if test.sum() == 0 or frame.loc[test, "y"].nunique() < 1:
        return
    y = frame["y"].to_numpy(int)
    weeks = frame["week_start"].astype(str).to_numpy()
    has_z = frame["z_true"].notna().any() if "z_true" in frame.columns else False
    oracle_p = frame["p_z"].to_numpy(dtype=float) if has_z else None
    if has_z and np.isfinite(oracle_p[test]).all():
        metrics = _metrics(frame.loc[test, "z_true"].to_numpy(int), oracle_p[test], weeks[test], n_boot=int(cfg["bootstrap"]))
        oracle = metrics["roc_auc"]
        metrics["oracle_skill"] = 1.0
        _record(rows, track, "oracle_p_z", "temporal", "z_true", metrics)
    else:
        oracle = float("nan")
    seeds = [int(s) for s in cfg["seeds"]]
    # Baselines and full HALO on every seed. Ablations use the shorter seed list.
    for seed in seeds:
        print(f"  {track} seed {seed} baselines")
        base_frame = _prepare_frame(frame, short_window=False)
        base_frame["split"] = frame["split"]
        scores = score_baselines(base_frame, seed)
        for name, pred in scores.items():
            metrics = _metrics(y[test], pred[test], weeks[test], n_boot=int(cfg["bootstrap"]), seed=seed)
            metrics["oracle_skill"] = _skill(metrics["roc_auc"], oracle)
            _record(rows, track, name, "temporal", "y", metrics, {"seed": seed})
            if has_z:
                zmetrics = _metrics(frame.loc[test, "z_true"].to_numpy(int), pred[test], weeks[test], n_boot=50, seed=seed)
                zmetrics["oracle_skill"] = _skill(zmetrics["roc_auc"], oracle)
                _record(rows, track, name, "temporal", "z_true", zmetrics, {"seed": seed})
        print(f"  {track} seed {seed} halo")
        halo = score_halo(base_frame, seed, {}, cfg)
        if seed == seeds[0] and track.startswith("sim_"):
            _geographic_eval(frame, base_frame, track, seed, cfg, rows)
        for key, target_name, target in (("p_obs", "y", y), ("psi", "z_true", frame["z_true"].to_numpy() if has_z else None)):
            if target is None or (isinstance(target, np.ndarray) and np.isnan(target).all()):
                if key == "psi":
                    continue
            use_y = target if key == "z_true" or key == "psi" else y
            if key == "p_obs":
                use_y = y
            else:
                use_y = frame["z_true"].to_numpy(int)
            metrics = _metrics(use_y[test], halo[key][test], weeks[test], n_boot=int(cfg["bootstrap"]), seed=seed)
            metrics["oracle_skill"] = _skill(metrics["roc_auc"], oracle)
            _record(rows, track, f"halo_{key}", "temporal", "z_true" if key == "psi" else "y", metrics, {"seed": seed})
        _triage_row(triage_rows, frame, halo, track, seed, bool(cfg.get("use_conformal", True)))
    if not ablate:
        return
    for name, flags in ABLATIONS.items():
        if name == "full":
            continue
        for seed in cfg["ablation_seeds"]:
            print(f"  ablation {name} seed {seed}")
            ab_frame = _prepare_frame(frame, short_window=bool(flags.get("short_window", False)))
            ab_frame["split"] = frame["split"]
            pred = score_halo(ab_frame, int(seed), {**flags, "single_member": True}, cfg)
            metrics = _metrics(y[test], pred["p_obs"][test], weeks[test], n_boot=50, seed=int(seed))
            metrics["oracle_skill"] = _skill(metrics["roc_auc"], oracle)
            _record(rows, track, f"ablation_{name}", "temporal", "y", metrics, {"seed": int(seed)})
            if has_z:
                zmetrics = _metrics(frame.loc[test, "z_true"].to_numpy(int), pred["psi"][test], weeks[test], n_boot=50, seed=int(seed))
                zmetrics["oracle_skill"] = _skill(zmetrics["roc_auc"], oracle)
                _record(rows, track, f"ablation_{name}", "temporal", "z_true", zmetrics, {"seed": int(seed)})


def _geographic_eval(frame, base_frame, track, seed, cfg, rows) -> None:
    """Train without held-out cells and their neighbours; score the held-out cells on test weeks."""
    if "geo_split" not in frame.columns:
        return
    geo = base_frame.copy()
    geo["split"] = "unused"
    train = (frame["split"] == "train") & (frame["geo_split"] == "train_geographic")
    val = (frame["split"] == "val") & (frame["geo_split"] == "train_geographic")
    test = (frame["split"] == "test") & (frame["geo_split"] == "test_geographic")
    if train.sum() < 20 or val.sum() < 5 or test.sum() < 5:
        print("  skip geographic", int(train.sum()), int(val.sum()), int(test.sum()))
        return
    geo.loc[train.to_numpy(), "split"] = "train"
    geo.loc[val.to_numpy(), "split"] = "val"
    geo.loc[test.to_numpy(), "split"] = "test"
    pred = score_baselines(geo, seed).get("lightgbm")
    y = geo["y"].to_numpy(int)
    weeks = geo["week_start"].astype(str).to_numpy()
    mask = geo["split"].to_numpy() == "test"
    if pred is not None:
        _record(rows, track, "lightgbm", "geographic", "y", _metrics(y[mask], pred[mask], weeks[mask], n_boot=50, seed=seed), {"seed": seed})
    halo = score_halo(geo, seed, {"single_member": True}, cfg)
    _record(rows, track, "halo_psi", "geographic", "y", _metrics(y[mask], halo["psi"][mask], weeks[mask], n_boot=50, seed=seed), {"seed": seed})


def _skill(auc: float, oracle: float) -> float:
    if not np.isfinite(auc) or not np.isfinite(oracle) or oracle <= 0.5:
        return float("nan")
    return float((auc - 0.5) / (oracle - 0.5))


def _triage_row(rows, frame, halo, track, seed, use_conformal: bool) -> None:
    calib = frame["split"].to_numpy() == "calib"
    test = frame["split"].to_numpy() == "test"
    if calib.sum() == 0 or test.sum() == 0:
        return
    scores = halo["psi"]
    if use_conformal:
        tau = choose_tau(frame.loc[calib, "y"].to_numpy(int), scores[calib], alpha=0.1)
    else:
        tau = 0.2
    decision = triage(scores[test], halo["uncertainty"][test], tau=tau, k=10)
    y = frame.loc[test, "y"].to_numpy(int)
    rows.append(
        {
            "track": track,
            "seed": seed,
            "tau": tau,
            "conformal": use_conformal,
            "miss_rate_no_alert": miss_rate(y, decision["no_alert"]),
            "dispatch_precision": float(y[decision["dispatch"]].mean()) if decision["dispatch"].any() else float("nan"),
            "verify_fraction": float(decision["verify"].mean()),
            "no_alert_fraction": float(decision["no_alert"].mean()),
            "n_positive_test": int(y.sum()),
        }
    )


def run(config_path: str | None = None) -> Path:
    cfg = load_config(config_path or ROOT / "experiments" / "configurations" / "halo_cpu.yaml")
    out = ROOT / cfg["results_dir"]
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    triage_rows: list[dict] = []
    sim_dir = ROOT / "data" / "processed" / "sim_v2"
    for rate, name in (("0p32", "sim_v2_report_0.32"), ("1p0", "sim_v2_report_1.0")):
        path = sim_dir / f"features_report_{rate}.csv"
        if not path.exists():
            print("missing", path)
            continue
        frame = pd.read_csv(path)
        frame["region"] = "western_ghats_sim"
        print("track", name, frame.shape)
        evaluate_track(frame, name, cfg, rows, triage_rows, ablate=(rate == "0p32"))
    raw_tracks = available_tracks()
    for name, events in raw_tracks.items():
        if events["date_precision"].eq("season").all():
            print("skip weekly model for seasonal-only", name, "events", len(events))
            continue
        panel = events_to_panel(events)
        panel["region"] = events["region"].iloc[0]
        print("track", name, "events", len(events), "panel", panel.shape, "positive", round(float(panel.y.mean()), 3))
        real_cfg = dict(cfg)
        real_cfg["seeds"] = cfg.get("real_seeds", cfg["seeds"][:3])
        real_cfg["ablation_seeds"] = []
        evaluate_track(panel, f"real_{name}", real_cfg, rows, triage_rows, ablate=False)
    pd.DataFrame(rows).to_csv(out / "metrics_by_seed.csv", index=False)
    if rows:
        summary = (
            pd.DataFrame(rows)
            .groupby(["track", "model", "split", "target"], as_index=False)
            .agg(
                roc_auc=("roc_auc", "mean"),
                roc_auc_std=("roc_auc", "std"),
                pr_auc=("pr_auc", "mean"),
                oracle_skill=("oracle_skill", "mean"),
                brier=("brier", "mean"),
                ece=("ece", "mean"),
                nll=("nll", "mean"),
                precision_at_10=("precision_at_10", "mean"),
                recall_at_10=("recall_at_10", "mean"),
                n=("n", "first"),
                n_positive=("n_positive", "first"),
                n_seeds=("roc_auc", "size"),
            )
        )
        summary.to_csv(out / "metrics_summary.csv", index=False)
    if triage_rows:
        pd.DataFrame(triage_rows).to_csv(out / "triage.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("wrote", out)
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the HWC-Shift v2 benchmark")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

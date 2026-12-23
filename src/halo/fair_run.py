"""Equal-budget comparison and model-agnostic triage for HWC-Shift v2.

Optuna uses the same trial count and the same temporal validation block for every model.
HALO-Net early-stops on a monitor slice of the training weeks, so the validation block is not used twice.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import ROOT, load_config
from src.evaluation.calibration import expected_calibration_error
from src.evaluation.alerts import precision_recall_at_k
from src.halo.baselines import FTTransformer, STGCNStyle, fit_lightgbm, fit_logistic, fit_xgboost, hotspot_scores, persistence_scores
from src.halo.benchmark import MODALITIES, REPORT_COLS, TREE_COLS, _prepare_frame
from src.halo.covariates import attach_elevation, attach_gbif, attach_power
from src.halo.sources import available_tracks, events_to_panel
from src.halo.splits import assign_geographic, assign_temporal
from src.halo.train import RunningScaler, fit_halo, focal_bce
from src.halo.train_v2 import fit_halo_v2
from src.halo.triage import domain_weights, legacy_empirical_tau, miss_rate, run_triage, triage

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _auc(y, p) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, p))


def _monitor_split(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    train_weeks = sorted(out.loc[out["split"] == "train", "week_start"].astype(str).unique())
    if len(train_weeks) < 8:
        return out
    cut = max(1, int(round(len(train_weeks) * 0.15)))
    hold = set(train_weeks[-cut:])
    mask = out["week_start"].astype(str).isin(hold) & (out["split"] == "train")
    out.loc[mask, "split"] = "monitor"
    return out


def _matrix(frame: pd.DataFrame):
    train = frame["split"].to_numpy() == "train"
    scaler = RunningScaler().fit(frame.loc[train, TREE_COLS].to_numpy(dtype=float))
    return scaler.transform(frame[TREE_COLS].to_numpy(dtype=float)), scaler


def _torch_predict(kind: str, x_train, y_train, x_all, nbr_all, seed: int, epochs: int, lr: float, d_model: int) -> np.ndarray:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FTTransformer(x_train.shape[1], d_model=d_model) if kind == "ft_transformer" else STGCNStyle(x_train.shape[1], d_model=d_model)
    model = model.to(device)
    if d_model % 4 != 0:
        raise ValueError("d_model must be divisible by 4")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.from_numpy(x_train.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_train.astype(np.float32)).to(device)
    nt = torch.from_numpy(nbr_all[: len(x_train)].astype(np.float32)).to(device)
    best, best_loss = None, float("inf")
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(xt) if kind == "ft_transformer" else model(xt, nt)
        loss = focal_bce(pred, yt, gamma=0.0)
        loss.backward()
        opt.step()
        value = float(loss.item())
        if value < best_loss:
            best_loss = value
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best:
        model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        full = torch.from_numpy(x_all.astype(np.float32)).to(device)
        nbr = torch.from_numpy(nbr_all.astype(np.float32)).to(device)
        out = model(full) if kind == "ft_transformer" else model(full, nbr)
    return out.detach().cpu().numpy()


def tune_and_fit(
    frame: pd.DataFrame,
    seed: int,
    n_trials: int,
    halo_epochs: int,
    trial_epochs: int,
    widths: list[int] | None = None,
    patience: int = 3,
    v2: dict | None = None,
) -> tuple[dict, dict]:
    """One Optuna study per model, then a refit at ``seed``. Studies share the validation block."""
    work = _monitor_split(frame)
    train = work["split"].to_numpy() == "train"
    val = frame["split"].to_numpy() == "val"
    x, _ = _matrix(work)
    # Matrix rows follow ``work`` order. Validation mask must be recomputed on ``work``.
    val = work["split"].to_numpy() == "val"
    y = work["y"].to_numpy(int)
    nbr = np.nan_to_num(work["nbr_hist_decay"].to_numpy(dtype=float), nan=0.0)
    scores = {
        "persistence": persistence_scores(work["hist_y_decay"].to_numpy()),
        "hotspot": hotspot_scores(work["hist_y_decay"].to_numpy(), work["nbr_hist_decay"].to_numpy()),
    }
    if len(np.unique(y[train])) < 2 or int(val.sum()) < 5:
        return scores, {}
    widths = widths or [16, 32]

    def study(name, objective):
        sampler = optuna.samplers.TPESampler(seed=seed)
        run = optuna.create_study(direction="maximize", sampler=sampler)
        run.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        return run.best_params

    def logistic_obj(trial):
        alpha = trial.suggest_float("alpha", 1e-3, 1e2, log=True)
        fitted = fit_logistic(x[train], y[train], alpha=alpha)
        return _auc(y[val], fitted.predict_proba(x[val])[:, 1])

    best_alpha = study("lr", logistic_obj)["alpha"]
    scores["logistic_regression"] = fit_logistic(x[train], y[train], alpha=best_alpha).predict_proba(x)[:, 1]
    scores["_lr_alpha"] = np.array([best_alpha])

    def lgb_obj(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 160),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 48),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 40),
        }
        fitted = fit_lightgbm(x[train], y[train], seed, **params)
        return _auc(y[val], fitted.predict_proba(x[val])[:, 1])

    lgb_params = study("lgb", lgb_obj)
    scores["lightgbm"] = fit_lightgbm(x[train], y[train], seed, **lgb_params).predict_proba(x)[:, 1]

    def xgb_obj(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 160),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
        }
        fitted = fit_xgboost(x[train], y[train], seed, **params)
        return _auc(y[val], fitted.predict_proba(x[val])[:, 1])

    xgb_params = study("xgb", xgb_obj)
    scores["xgboost"] = fit_xgboost(x[train], y[train], seed, **xgb_params).predict_proba(x)[:, 1]

    def torch_obj(kind):
        def objective(trial):
            d_model = trial.suggest_categorical("d_model", widths)
            lr = trial.suggest_float("lr", 1e-3, 2e-2, log=True)
            pred = _torch_predict(kind, x[train], y[train], x, nbr, seed, trial_epochs, lr, d_model)
            return _auc(y[val], pred[val])
        return objective

    torch_params = {}
    for kind in ("ft_transformer", "stgcn"):
        torch_params[kind] = study(kind, torch_obj(kind))
        scores[kind] = _torch_predict(
            kind, x[train], y[train], x, nbr, seed, halo_epochs,
            torch_params[kind]["lr"], int(torch_params[kind]["d_model"]),
        )

    def halo_obj(trial, flags):
        lr = trial.suggest_float("lr", 1e-3, 2e-2, log=True)
        tuned = work.copy()
        _, _, pred = fit_halo(
            tuned, MODALITIES, REPORT_COLS,
            epochs=trial_epochs, patience=min(2, patience), lr=lr, seed=seed, flags=flags,
            region_col="region" if "region" in tuned.columns else None,
        )
        return _auc(y[val], pred["p_obs"][val])

    halo_params = study("halo", lambda trial: halo_obj(trial, {"use_reporting": True}))
    single_params = study("halo_single", lambda trial: halo_obj(trial, {"use_reporting": False}))
    for name, params, flags in (
        ("halo", halo_params, {"use_reporting": True}),
        ("halo_single", single_params, {"use_reporting": False}),
    ):
        _, _, pred = fit_halo(
            work, MODALITIES, REPORT_COLS,
            epochs=halo_epochs, patience=patience, lr=float(params["lr"]), seed=seed, flags=flags,
            region_col="region" if "region" in work.columns else None,
        )
        scores[name] = pred
    v2 = v2 or {}
    v2_widths = list(v2.get("widths", [64, 128]))
    v2_epochs = int(v2.get("epochs", halo_epochs))
    v2_trial_epochs = int(v2.get("trial_epochs", trial_epochs))
    v2_members = int(v2.get("members", 3))
    v2_batch = int(v2.get("batch_size", 256))
    v2_dropout = float(v2.get("dropout", 0.1))
    lgb_clean = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in lgb_params.items()}

    def halo_v2_obj(trial):
        lr = trial.suggest_float("lr", 1e-3, 2e-2, log=True)
        d_model = trial.suggest_categorical("d_model", v2_widths)
        pred = fit_halo_v2(
            work,
            epochs=v2_trial_epochs,
            patience=min(2, patience),
            lr=lr,
            seed=seed,
            d_model=int(d_model),
            batch_size=v2_batch,
            dropout=v2_dropout,
            members=1,
            lr_alpha=float(best_alpha),
            lgb_params=lgb_clean,
        )
        rank = pred["psi"]
        return _auc(y[val], rank[val])

    v2_params = study("halo_v2", halo_v2_obj)
    scores["halo_v2"] = fit_halo_v2(
        work,
        epochs=v2_epochs,
        patience=patience,
        lr=float(v2_params["lr"]),
        seed=seed,
        d_model=int(v2_params["d_model"]),
        batch_size=v2_batch,
        dropout=v2_dropout,
        members=v2_members,
        lr_alpha=float(best_alpha),
        lgb_params=lgb_clean,
    )
    params = {
        "logistic_regression": {"alpha": float(best_alpha)},
        "lightgbm": lgb_clean,
        "xgboost": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in xgb_params.items()},
        "ft_transformer": {"lr": float(torch_params["ft_transformer"]["lr"]), "d_model": int(torch_params["ft_transformer"]["d_model"])},
        "stgcn": {"lr": float(torch_params["stgcn"]["lr"]), "d_model": int(torch_params["stgcn"]["d_model"])},
        "halo": {"lr": float(halo_params["lr"])},
        "halo_single": {"lr": float(single_params["lr"])},
        "halo_v2": {
            "lr": float(v2_params["lr"]),
            "d_model": int(v2_params["d_model"]),
            "members": v2_members,
            "batch_size": v2_batch,
            "dropout": v2_dropout,
            "lr_alpha": float(best_alpha),
            "lgb_params": lgb_clean,
        },
    }
    return scores, params


def paired_bootstrap(y, p_a, p_b, weeks, n_boot: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    unique = np.unique(weeks)
    diffs = []
    for _ in range(n_boot):
        take = rng.choice(unique, size=len(unique), replace=True)
        yy, aa, bb = [], [], []
        for week in take:
            mask = weeks == week
            yy.append(y[mask])
            aa.append(p_a[mask])
            bb.append(p_b[mask])
        y2, a2, b2 = np.concatenate(yy), np.concatenate(aa), np.concatenate(bb)
        if len(np.unique(y2)) < 2:
            continue
        diffs.append(_auc(y2, a2) - _auc(y2, b2))
    diffs = np.asarray(diffs)
    if len(diffs) == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "diff": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def _load_tracks(cfg: dict) -> dict[str, pd.DataFrame]:
    tracks = {}
    sim = pd.read_csv(ROOT / "data" / "processed" / "sim_v2" / "features_report_0p32.csv")
    sim["region"] = "western_ghats_sim"
    sim["label_note"] = "SIMULATED"
    tracks["T0_sim_report_0.32"] = sim
    cache = ROOT / "data" / "hwc_shift_raw" / "power_tracks"
    notes = {}
    wanted = set(cfg.get("focus_tracks", [])) | set(cfg.get("extra_tracks", []))
    for name, events in available_tracks().items():
        track_name = f"real_{name}"
        if wanted and track_name not in wanted and name not in wanted:
            notes[name] = {"skipped": "not requested by this config"}
            continue
        if "date_precision" in events.columns and events["date_precision"].eq("season").all():
            notes[name] = {"skipped": "season resolution only"}
            continue
        try:
            panel = events_to_panel(events)
            panel["region"] = str(events["region"].iloc[0])
            panel, info = attach_power(panel, cache / name, max_cells=int(cfg.get("max_power_cells", 24)))
            panel, gbif_info = attach_gbif(panel, cache / name / "gbif")
            panel, elev_info = attach_elevation(panel, cache / name / "elevation.json")
        except Exception as exc:
            notes[name] = {"skipped": f"failed while building the panel: {exc}"}
            print("skip track", name, exc)
            continue
        notes[name] = {"power": info, "gbif": gbif_info, "elevation": elev_info}
        weather_n = int(panel["rain_lag1"].notna().sum()) if "rain_lag1" in panel.columns else 0
        print("covariates", name, "rows", len(panel), "weather", weather_n, "gbif", gbif_info.get("records"), gbif_info.get("skipped"))
        tracks[f"real_{name}"] = panel
    (ROOT / cfg["results_dir"]).mkdir(parents=True, exist_ok=True)
    (ROOT / cfg["results_dir"] / "weather_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return tracks


def _summarise_metrics(y, p, weeks, n_boot: int = 200, seed: int = 0) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    weeks = np.asarray(weeks)
    if len(y) == 0 or len(np.unique(y)) < 2:
        auc = float("nan")
        ap = float("nan")
    else:
        auc = float(roc_auc_score(y, p))
        ap = float(average_precision_score(y, p))
    low, high = float("nan"), float("nan")
    unique = np.unique(weeks) if len(weeks) else np.array([])
    if len(unique) >= 4 and len(y) and len(np.unique(y)) > 1:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(int(n_boot)):
            take = rng.choice(unique, size=len(unique), replace=True)
            parts_y, parts_p = [], []
            for week in take:
                mask = weeks == week
                parts_y.append(y[mask])
                parts_p.append(p[mask])
            yy = np.concatenate(parts_y)
            if len(np.unique(yy)) < 2:
                continue
            boots.append(_auc(yy, np.concatenate(parts_p)))
        if boots:
            low = float(np.percentile(boots, 2.5))
            high = float(np.percentile(boots, 97.5))
    return {
        "roc_auc": auc,
        "roc_auc_ci_low": low,
        "roc_auc_ci_high": high,
        "pr_auc": ap,
        "ece": float(expected_calibration_error(y, np.clip(p, 0, 1))) if len(y) else float("nan"),
        "precision_at_10": precision_recall_at_k(y, p, 10)["precision_at_k"] if len(y) else float("nan"),
        "n": int(len(y)),
        "n_positive": int(y.sum()),
    }


def fit_from_params(frame: pd.DataFrame, seed: int, params: dict, halo_epochs: int, patience: int, v2: dict | None = None) -> dict:
    """Refit every model at hyperparameters already chosen on the temporal validation block."""
    work = _monitor_split(frame)
    train = work["split"].to_numpy() == "train"
    x, _ = _matrix(work)
    y = work["y"].to_numpy(int)
    nbr = np.nan_to_num(work["nbr_hist_decay"].to_numpy(dtype=float), nan=0.0)
    scores = {
        "persistence": persistence_scores(work["hist_y_decay"].to_numpy()),
        "hotspot": hotspot_scores(work["hist_y_decay"].to_numpy(), work["nbr_hist_decay"].to_numpy()),
    }
    if not params or len(np.unique(y[train])) < 2:
        return scores
    if "logistic_regression" in params:
        scores["logistic_regression"] = fit_logistic(x[train], y[train], alpha=float(params["logistic_regression"]["alpha"])).predict_proba(x)[:, 1]
    if "lightgbm" in params:
        scores["lightgbm"] = fit_lightgbm(x[train], y[train], seed, **params["lightgbm"]).predict_proba(x)[:, 1]
    if "xgboost" in params:
        scores["xgboost"] = fit_xgboost(x[train], y[train], seed, **params["xgboost"]).predict_proba(x)[:, 1]
    for kind in ("ft_transformer", "stgcn"):
        if kind in params:
            scores[kind] = _torch_predict(kind, x[train], y[train], x, nbr, seed, halo_epochs, float(params[kind]["lr"]), int(params[kind]["d_model"]))
    for name, flags in (("halo", {"use_reporting": True}), ("halo_single", {"use_reporting": False})):
        if name not in params:
            continue
        _, _, pred = fit_halo(
            work, MODALITIES, REPORT_COLS,
            epochs=halo_epochs, patience=patience, lr=float(params[name]["lr"]), seed=seed, flags=flags,
            region_col="region" if "region" in work.columns else None,
        )
        scores[name] = pred
    if "halo_v2" in params:
        v2 = v2 or {}
        spec = params["halo_v2"]
        scores["halo_v2"] = fit_halo_v2(
            work,
            epochs=int(v2.get("epochs", halo_epochs)),
            patience=patience,
            lr=float(spec["lr"]),
            seed=seed,
            d_model=int(spec["d_model"]),
            batch_size=int(spec.get("batch_size", v2.get("batch_size", 256))),
            dropout=float(spec.get("dropout", v2.get("dropout", 0.1))),
            members=int(spec.get("members", v2.get("members", 3))),
            lr_alpha=float(spec.get("lr_alpha", params.get("logistic_regression", {}).get("alpha", 1.0))),
            lgb_params=spec.get("lgb_params", params.get("lightgbm")),
        )
    return scores


def as_geographic(prepared: pd.DataFrame, geo_seed: int) -> pd.DataFrame | None:
    """Train on non-held-out cells. Test is the held-out cells in the temporal test weeks."""
    tagged = assign_geographic(prepared, seed=geo_seed)
    if "geo_split" not in tagged.columns or tagged["geo_split"].nunique() < 2:
        return None
    out = prepared.copy()
    out["split"] = "unused"
    train = (prepared["split"] == "train") & (tagged["geo_split"] == "train_geographic")
    val = (prepared["split"] == "val") & (tagged["geo_split"] == "train_geographic")
    calib = (prepared["split"] == "calib") & (tagged["geo_split"] == "train_geographic")
    test = (prepared["split"] == "test") & (tagged["geo_split"] == "test_geographic")
    if int(train.sum()) < 20 or int(val.sum()) < 5 or int(test.sum()) < 5 or int(calib.sum()) < 5:
        return None
    out.loc[train.to_numpy(), "split"] = "train"
    out.loc[val.to_numpy(), "split"] = "val"
    out.loc[calib.to_numpy(), "split"] = "calib"
    out.loc[test.to_numpy(), "split"] = "test"
    return out


def _legacy_miss(rank, y, z, calib, test, alpha, k) -> float:
    tau = legacy_empirical_tau(y[calib], rank[calib], alpha)
    decision = triage(rank[test], np.zeros(int(np.asarray(test).sum())), tau=tau, k=k)
    target = z[test] if z is not None else y[test]
    return miss_rate(np.asarray(target).astype(int), decision["no_alert"])


def _consume(name, frame, fitted, split_name, seed, cfg, metric_rows, triage_rows, alpha_rows, stored, weights):
    test = frame["split"].to_numpy() == "test"
    calib = frame["split"].to_numpy() == "calib"
    y = frame["y"].to_numpy(int)
    weeks = frame["week_start"].astype(str).to_numpy()
    has_z = "z_true" in frame.columns and frame["z_true"].notna().any()
    z = frame["z_true"].to_numpy() if has_z else None
    distance = frame["sp_dist_populated_km"].fillna(0).to_numpy(dtype=float)
    note = str(frame["label_note"].iloc[0]) if "label_note" in frame.columns else "REAL"
    for model, pred in fitted.items():
        if str(model).startswith("_"):
            continue
        if isinstance(pred, dict):
            values = pred["psi"] if has_z else pred["p_obs"]
            reported = pred["p_obs"]
            rho = pred.get("rho")
            uncertainty = pred.get("uncertainty")
        else:
            values = np.asarray(pred, dtype=float)
            reported = values
            rho = None
            uncertainty = None
        stats = _summarise_metrics(z[test] if has_z else y[test], values[test], weeks[test], n_boot=int(cfg.get("bootstrap", 200)), seed=seed)
        metric_rows.append({"track": name, "model": model, "seed": seed, "split": split_name, "target": "z_true" if has_z else "y", "label_note": note, **stats})
        if has_z:
            ystats = _summarise_metrics(y[test], reported[test], weeks[test], n_boot=int(cfg.get("bootstrap", 200)), seed=seed)
            metric_rows.append({"track": name, "model": model, "seed": seed, "split": split_name, "target": "y", "label_note": "SIMULATED", **ystats})
        result = run_triage(
            reported, y, weeks, calib, test,
            alpha=float(cfg["alpha"]), k=int(cfg["alert_k"]), gamma=float(cfg["aci_gamma"]),
            y_latent=z if has_z else None,
            rho=rho if isinstance(pred, dict) else None,
            distance=distance, z_for_rho=z if has_z else None,
            weights=weights,
            uncertainty=None if uncertainty is None else np.asarray(uncertainty),
        )
        legacy = _legacy_miss(result["rank_scores"], y, z if has_z else None, calib, test, float(cfg["alpha"]), int(cfg["alert_k"]))
        triage_rows.append({
            "track": name,
            "model": model,
            "seed": seed,
            "split": split_name,
            "calibration": result["calibration"],
            "legacy_miss": legacy,
            "static_miss_reported": result["static_miss_rate"],
            "static_latent_miss": result["static_latent_miss_rate"],
            "adaptive_miss_reported": result["adaptive_miss_rate"],
            "latent_miss": result["latent_miss_rate"],
            "verify_fraction": result["verify_fraction"],
            "no_alert_fraction": result["no_alert_fraction"],
            "dispatch_precision": result["dispatch_precision"],
            "evaluated_against": result["evaluated_against"],
            "label_note": note,
        })
        if split_name == "temporal" and name == "T0_sim_report_0.32" and seed == int(cfg["seeds"][0]) and model in {"logistic_regression", "halo", "halo_v2"}:
            stored[model] = (reported, result["rank_scores"], y, z, weeks, calib, test)
            for alpha in cfg.get("alpha_grid", [0.05, 0.1, 0.2, 0.3]):
                swept = run_triage(
                    reported, y, weeks, calib, test, alpha=float(alpha), k=int(cfg["alert_k"]),
                    gamma=float(cfg["aci_gamma"]), y_latent=z, distance=distance, z_for_rho=z,
                )
                alpha_rows.append({
                    "model": model, "alpha": float(alpha), "latent_miss": swept["latent_miss_rate"],
                    "reported_miss": swept["adaptive_miss_rate"], "verify_fraction": swept["verify_fraction"],
                    "static_latent_miss": swept["static_latent_miss_rate"], "label_note": "SIMULATED",
                })


def run(config_path: str | None = None) -> Path:
    cfg = load_config(config_path or ROOT / "experiments" / "configurations" / "halo_fair_cpu.yaml")
    out = ROOT / cfg["results_dir"]
    out.mkdir(parents=True, exist_ok=True)
    tracks = _load_tracks(cfg)
    metric_rows = []
    triage_rows = []
    alpha_rows = []
    stored = {}
    kept_frames = {}
    param_log = []
    focus = set(cfg.get("focus_tracks", list(tracks)))
    for name, frame in tracks.items():
        if name not in focus and name not in cfg.get("extra_tracks", []):
            continue
        print("track", name, frame.shape, "weather finite", int(frame["rain_lag1"].notna().sum()) if "rain_lag1" in frame.columns else 0)
        prepared = assign_temporal(_prepare_frame(frame))
        prepared["label_note"] = frame.get("label_note", pd.Series(["REAL"] * len(frame))).iloc[0] if "label_note" not in prepared.columns else prepared["label_note"]
        if "label_note" not in frame.columns:
            prepared["label_note"] = "REAL"
        else:
            prepared["label_note"] = frame["label_note"].iloc[0]
        kept_frames[name] = prepared
        for seed in cfg["seeds"]:
            print(" ", name, "seed", seed, flush=True)
            try:
                v2_cfg = {
                    "epochs": int(cfg.get("halo_v2_epochs", cfg["halo_epochs"])),
                    "trial_epochs": int(cfg.get("halo_v2_trial_epochs", cfg["trial_epochs"])),
                    "widths": list(cfg.get("halo_v2_widths", [64, 128])),
                    "members": int(cfg.get("halo_v2_members", 3)),
                    "batch_size": int(cfg.get("halo_v2_batch_size", 256)),
                    "dropout": float(cfg.get("halo_v2_dropout", 0.1)),
                }
                fitted, params = tune_and_fit(
                    prepared, int(seed), int(cfg["n_trials"]), int(cfg["halo_epochs"]), int(cfg["trial_epochs"]),
                    widths=list(cfg.get("torch_widths", [16, 32])), patience=int(cfg.get("patience", 3)),
                    v2=v2_cfg,
                )
            except Exception as exc:
                print("  failed", name, seed, exc)
                continue
            param_log.append({"track": name, "seed": int(seed), "params": params})
            _consume(name, prepared, fitted, "temporal", int(seed), cfg, metric_rows, triage_rows, alpha_rows, stored, weights=None)
            geo = as_geographic(prepared, int(cfg.get("geo_seed", 42))) if cfg.get("run_geographic", True) else None
            if geo is not None and params:
                try:
                    geo_scores = fit_from_params(geo, int(seed), params, int(cfg["halo_epochs"]), int(cfg.get("patience", 3)), v2=v2_cfg)
                except Exception as exc:
                    print("  geographic failed", name, seed, exc)
                    geo_scores = {}
                if geo_scores:
                    x_geo, _ = _matrix(geo)
                    train_m = geo["split"].to_numpy() == "train"
                    test_m = geo["split"].to_numpy() == "test"
                    weights = domain_weights(x_geo[train_m], x_geo[test_m], x_geo)
                    _consume(name, geo, geo_scores, "geographic", int(seed), cfg, metric_rows, triage_rows, alpha_rows, stored, weights=weights)
        # Persist partial results so a long run is not lost.
        pd.DataFrame(metric_rows).to_csv(out / "metrics_by_seed.csv", index=False)
        pd.DataFrame(triage_rows).to_csv(out / "triage_by_model.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    triage = pd.DataFrame(triage_rows)
    metrics.to_csv(out / "metrics_by_seed.csv", index=False)
    triage.to_csv(out / "triage_by_model.csv", index=False)
    (out / "chosen_hyperparameters.json").write_text(json.dumps(param_log, indent=2), encoding="utf-8")
    if len(metrics):
        summary = metrics.groupby(["track", "model", "target", "split"], as_index=False).agg(
            roc_auc=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
            roc_auc_ci_low=("roc_auc_ci_low", "mean"), roc_auc_ci_high=("roc_auc_ci_high", "mean"),
            pr_auc=("pr_auc", "mean"), ece=("ece", "mean"),
            precision_at_10=("precision_at_10", "mean"), n=("n", "first"), n_positive=("n_positive", "first"), n_seeds=("seed", "nunique"),
        )
        summary.to_csv(out / "metrics_summary.csv", index=False)
    ablation = _run_ablations(kept_frames, cfg, out) if cfg.get("run_ablations", True) else pd.DataFrame()
    if len(ablation):
        ablation.to_csv(out / "ablation_by_seed.csv", index=False)
    v2_ablation = _run_v2_ablations(kept_frames, cfg, out) if cfg.get("run_v2_ablations", True) else pd.DataFrame()
    if len(v2_ablation):
        v2_ablation.to_csv(out / "halo_v2_ablation_by_seed.csv", index=False)
    if alpha_rows:
        pd.DataFrame(alpha_rows).to_csv(out / "miss_vs_alpha.csv", index=False)
        _plot(out)
    if stored:
        pk_rows = []
        for model, pack in stored.items():
            _, rank, _, z, _, _, test0 = pack
            for k in (1, 5, 10, 20, 50):
                pk_rows.append({
                    "model": model,
                    "k": k,
                    "precision_at_k": precision_recall_at_k(np.asarray(z)[test0].astype(int), rank[test0], k)["precision_at_k"],
                    "label_note": "SIMULATED",
                })
        pd.DataFrame(pk_rows).to_csv(out / "precision_at_k.csv", index=False)
    paired_payload = {}
    if "logistic_regression" in stored and "halo" in stored:
        _, rank_lr, y0, z0, weeks0, _, test0 = stored["logistic_regression"]
        _, rank_h, _, _, _, _, _ = stored["halo"]
        paired = paired_bootstrap(z0[test0], rank_h[test0], rank_lr[test0], weeks0[test0], n_boot=int(cfg.get("bootstrap", 200)))
        paired.update({"comparison": "halo_minus_logistic_on_z", "track": "T0_sim_report_0.32", "label_note": "SIMULATED"})
        paired_payload["halo"] = paired
    if "logistic_regression" in stored and "halo_v2" in stored:
        _, rank_lr, y0, z0, weeks0, _, test0 = stored["logistic_regression"]
        _, rank_v2, _, _, _, _, _ = stored["halo_v2"]
        paired_v2 = paired_bootstrap(z0[test0], rank_v2[test0], rank_lr[test0], weeks0[test0], n_boot=int(cfg.get("bootstrap", 200)))
        paired_v2.update({"comparison": "halo_v2_minus_logistic_on_z", "track": "T0_sim_report_0.32", "label_note": "SIMULATED"})
        paired_payload["halo_v2"] = paired_v2
    if paired_payload:
        (out / "paired_test.json").write_text(json.dumps(paired_payload, indent=2), encoding="utf-8")
    _write_halo_values(out, metrics, triage, ablation, write_paper=bool(cfg.get("write_paper_json", True)))
    print("wrote", out)
    return out


def _plot(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curve = pd.read_csv(out / "miss_vs_alpha.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    for model, ax_i in (("logistic_regression", 0), ("halo_v2", 1)):
        part = curve[curve["model"] == model]
        if part.empty:
            continue
        axes[0].plot(part["alpha"], part["latent_miss"], marker="o", label=model)
    axes[0].plot([0, 0.35], [0, 0.35], color="0.5", lw=1)
    axes[0].set_xlabel("Target miss rate alpha")
    axes[0].set_ylabel("Realised latent miss rate")
    axes[0].set_title("SIMULATED T0: miss rate vs alpha")
    axes[0].legend(fontsize=8)
    pk_path = out / "precision_at_k.csv"
    if pk_path.exists():
        pk = pd.read_csv(pk_path)
        for model, part in pk.groupby("model"):
            axes[1].plot(part["k"], part["precision_at_k"], marker="o", label=model)
        axes[1].set_xlabel("k")
        axes[1].set_ylabel("Precision@k on latent z")
        axes[1].legend(fontsize=8)
    axes[1].set_title("SIMULATED T0")
    fig.tight_layout()
    fig.savefig(out / "fig8_miss_and_precision.png", dpi=120)
    plt.close(fig)


_ABLATION_FLAGS = {
    "full_fixed": {},
    "no_graph": {"use_graph": False},
    "no_stpp": {"use_stpp": False},
    "single_head": {"use_reporting": False},
    "no_moddrop": {"use_moddrop": False},
    "no_mmoe_aux": {"use_mmoe": False, "use_aux": False},
    "no_dann": {"use_dann": False},
    "no_aggregate": {"use_aggregate": False},
}


def _run_ablations(frames: dict, cfg: dict, out: Path) -> pd.DataFrame:
    """Fixed learning rate, so the delta is not mixed with the Optuna search."""
    rows = []
    wanted = [t for t in ("T0_sim_report_0.32", "real_mudumalai", "real_akita") if t in frames]
    epochs = int(cfg.get("ablation_epochs", 8))
    lr = float(cfg.get("ablation_lr", 0.003))
    patience = int(cfg.get("patience", 3))
    for track in wanted:
        frame = frames[track]
        has_z = "z_true" in frame.columns and frame["z_true"].notna().any()
        test = frame["split"].to_numpy() == "test"
        y = frame["y"].to_numpy(int)
        z = frame["z_true"].to_numpy(int) if has_z else y
        for seed in cfg.get("ablation_seeds", [0]):
            for name, flags in _ABLATION_FLAGS.items():
                print("  ablation", track, name, "seed", seed, flush=True)
                try:
                    _, _, pred = fit_halo(
                        _monitor_split(frame), MODALITIES, REPORT_COLS,
                        epochs=epochs, patience=patience, lr=lr, seed=int(seed), flags=flags,
                        region_col="region" if "region" in frame.columns else None,
                    )
                except Exception as exc:
                    print("  ablation failed", name, exc)
                    continue
                rank = pred["psi"] if has_z else pred["p_obs"]
                point = _summarise_metrics(z[test], rank[test], frame["week_start"].astype(str).to_numpy()[test], n_boot=50, seed=int(seed))
                reported = _summarise_metrics(y[test], pred["p_obs"][test], frame["week_start"].astype(str).to_numpy()[test], n_boot=20, seed=int(seed))
                rows.append({
                    "track": track, "removed": name, "seed": int(seed),
                    "roc_auc": point["roc_auc"], "precision_at_10": point["precision_at_10"],
                    "pr_auc": reported["pr_auc"], "ece": reported["ece"],
                    "label_note": "SIMULATED" if track.startswith("T0") else "REAL",
                })
                pd.DataFrame(rows).to_csv(out / "ablation_by_seed.csv", index=False)
    return pd.DataFrame(rows)


def _run_v2_ablations(frames: dict, cfg: dict, out: Path) -> pd.DataFrame:
    """Fixed learning rate residual ablations. Gate still uses monitor rows only."""
    rows = []
    wanted = [t for t in ("T0_sim_report_0.32", "real_mudumalai", "real_akita") if t in frames]
    epochs = int(cfg.get("halo_v2_ablation_epochs", cfg.get("ablation_epochs", 8)))
    lr = float(cfg.get("ablation_lr", 0.003))
    patience = int(cfg.get("patience", 3))
    d_model = int(cfg.get("halo_v2_widths", [64])[0])
    flags = {
        "full_fixed": {},
        "no_residual": {"use_residual": False},
        "no_stpp": {"use_stpp": False},
    }
    for track in wanted:
        frame = frames[track]
        has_z = "z_true" in frame.columns and frame["z_true"].notna().any()
        test = frame["split"].to_numpy() == "test"
        y = frame["y"].to_numpy(int)
        z = frame["z_true"].to_numpy(int) if has_z else y
        for seed in cfg.get("ablation_seeds", [0]):
            for name, flag in flags.items():
                print("  v2 ablation", track, name, "seed", seed, flush=True)
                try:
                    pred = fit_halo_v2(
                        _monitor_split(frame),
                        epochs=epochs,
                        patience=patience,
                        lr=lr,
                        seed=int(seed),
                        d_model=d_model,
                        members=1,
                        flags=flag,
                    )
                except Exception as exc:
                    print("  v2 ablation failed", name, exc)
                    continue
                rank = pred["psi"]
                point = _summarise_metrics(z[test], rank[test], frame["week_start"].astype(str).to_numpy()[test], n_boot=50, seed=int(seed))
                reported = _summarise_metrics(y[test], pred["p_obs"][test], frame["week_start"].astype(str).to_numpy()[test], n_boot=20, seed=int(seed))
                rows.append({
                    "track": track, "removed": name, "seed": int(seed),
                    "roc_auc": point["roc_auc"], "precision_at_10": point["precision_at_10"],
                    "pr_auc": reported["pr_auc"], "ece": reported["ece"],
                    "gate": pred.get("gate"), "anchor": pred.get("anchor"),
                    "label_note": "SIMULATED" if track.startswith("T0") else "REAL",
                })
                pd.DataFrame(rows).to_csv(out / "halo_v2_ablation_by_seed.csv", index=False)
    return pd.DataFrame(rows)


def _mean(frame, track, model, target, column, split: str = "temporal"):
    if frame is None or len(frame) == 0 or "target" not in frame.columns:
        return None
    part = frame[(frame.track == track) & (frame.model == model) & (frame.target == target)]
    if "split" in part.columns:
        part = part[part["split"] == split]
    if part.empty or column not in part.columns:
        return None
    value = part[column].mean()
    return None if pd.isna(value) else round(float(value), 3)


def _delta(ablation: pd.DataFrame, track: str, removed: str, column: str):
    if ablation is None or len(ablation) == 0:
        return None
    part = ablation[(ablation.track == track) & (ablation.removed.isin([removed, "full_fixed"]))]
    if part.empty:
        return None
    full = part.loc[part.removed == "full_fixed", column].mean()
    gone = part.loc[part.removed == removed, column].mean()
    if pd.isna(full) or pd.isna(gone):
        return None
    return round(float(gone - full), 3)


def _write_halo_values(out: Path, metrics: pd.DataFrame, triage: pd.DataFrame, ablation: pd.DataFrame, write_paper: bool = True) -> None:
    """Schema matches the paper placeholder. Null means this CPU run did not produce that cell."""
    def cell(track, model, target, column):
        return _mean(metrics, track, model, target, column)

    def miss(track, model):
        if triage is None or len(triage) == 0:
            return None, None
        part = triage[(triage.track == track) & (triage.model == model)]
        if "split" in part.columns:
            part = part[part["split"] == "temporal"]
        if part.empty:
            return None, None
        column = "latent_miss" if part["latent_miss"].notna().any() else "adaptive_miss_reported"
        return round(float(part[column].mean()), 3), round(float(part["verify_fraction"].mean()), 3)

    order = [
        ("Oracle $p_z$ (simulator)", None),
        ("Persistence", "persistence"),
        ("Recency hotspot", "hotspot"),
        ("Logistic regression", "logistic_regression"),
        ("LightGBM", "lightgbm"),
        ("XGBoost", "xgboost"),
        ("TabPFN v2", None),
        ("FT-Transformer", "ft_transformer"),
        ("STGCN", "stgcn"),
        ("HALO-Net, single head (no $\\rho$)", "halo_single"),
        ("HALO-Net", "halo"),
        ("HALO-Net v2", "halo_v2"),
    ]
    main = []
    for label, key in order:
        if label.startswith("Oracle"):
            diag = json.loads((ROOT / "data" / "processed" / "sim_v2" / "simulator_diagnostics.json").read_text())
            oracle_p10 = None
            try:
                feat = assign_temporal(pd.read_csv(ROOT / "data" / "processed" / "sim_v2" / "features_report_0p32.csv"))
                mask = feat["split"].to_numpy() == "test"
                oracle_p10 = round(float(precision_recall_at_k(feat.loc[mask, "z_true"].to_numpy(int), feat.loc[mask, "p_z"].to_numpy(float), 10)["precision_at_k"]), 3)
            except Exception:
                oracle_p10 = None
            main.append({"model": label, "t0_roc": round(float(diag["oracle_roc_auc_z"]), 3), "t0_p10": oracle_p10, "t1_roc": "--", "t1_ap": "--", "t3_roc": "--", "t3_ece": "--", "miss": "--", "verify": "--"})
            continue
        if key is None:
            main.append({"model": label, "t0_roc": None, "t0_p10": None, "t1_roc": None, "t1_ap": None, "t3_roc": None, "t3_ece": None, "miss": None, "verify": None, "reason": "not installed in this CPU run"})
            continue
        m_miss, m_verify = miss("T0_sim_report_0.32", key)
        main.append({
            "model": label,
            "t0_roc": cell("T0_sim_report_0.32", key, "z_true", "roc_auc"),
            "t0_p10": cell("T0_sim_report_0.32", key, "z_true", "precision_at_10"),
            "t1_roc": cell("real_mudumalai", key, "y", "roc_auc"),
            "t1_ap": cell("real_mudumalai", key, "y", "pr_auc"),
            "t3_roc": cell("real_akita", key, "y", "roc_auc"),
            "t3_ece": cell("real_akita", key, "y", "ece"),
            "miss": m_miss,
            "verify": m_verify,
        })
    reasons = {
        "$-$ FM tokens (hand features)": "no foundation-model embeddings were computed in this run",
        "$-$ S2 multi-region pretraining": "multi-region pretraining was not implemented",
        "$-$ S1 simulator pretraining": "simulator pretraining was not implemented",
        "$-$ corridor edges": "the hidden corridor graph is not a model input; only grid adjacency is used",
        "$-$ media covariate in $\\rho$": "no media series was joined",
    }
    runnable = {
        "$-$ graph edges (C3)": "no_graph",
        "$-$ STPP head (weekly BCE)": "no_stpp",
        "\\textbf{$-$ reporting head (single head)}": "single_head",
        "$-$ ModDrop / absent tokens": "no_moddrop",
        "$-$ MMoE and auxiliary heads": "no_mmoe_aux",
        "$-$ DANN (C8)": "no_dann",
        "$-$ aggregate loss (C9)": "no_aggregate",
    }
    ablation_rows = []
    for label, reason in reasons.items():
        ablation_rows.append({"removed": label, "d_roc_t0": None, "d_p10_t0": None, "d_ap_t1": None, "d_ece": None, "reason": reason})
    for label, key in runnable.items():
        ablation_rows.append({
            "removed": label,
            "d_roc_t0": _delta(ablation, "T0_sim_report_0.32", key, "roc_auc"),
            "d_p10_t0": _delta(ablation, "T0_sim_report_0.32", key, "precision_at_10"),
            "d_ap_t1": _delta(ablation, "real_mudumalai", key, "pr_auc"),
            "d_ece": _delta(ablation, "real_akita", key, "ece"),
            "reason": "delta = fixed-learning-rate model without the component, minus the fixed-learning-rate full model. T0 is SIMULATED latent z. T1 AP is Mudumalai reported labels. d_ece is Akita reported-label ECE.",
        })
    ablation_rows.append({
        "removed": "$-$ adaptive / weighted conformal",
        "d_roc_t0": 0.0,
        "d_p10_t0": 0.0,
        "d_ap_t1": 0.0,
        "d_ece": 0.0,
        "reason": "conformal triage does not change ranking scores, so these deltas are 0 by construction",
    })
    # Keep the paper's row order.
    order_removed = [
        "$-$ FM tokens (hand features)",
        "$-$ S2 multi-region pretraining",
        "$-$ S1 simulator pretraining",
        "$-$ graph edges (C3)",
        "$-$ corridor edges",
        "$-$ STPP head (weekly BCE)",
        "\\textbf{$-$ reporting head (single head)}",
        "$-$ media covariate in $\\rho$",
        "$-$ ModDrop / absent tokens",
        "$-$ MMoE and auxiliary heads",
        "$-$ DANN (C8)",
        "$-$ aggregate loss (C9)",
        "$-$ adaptive / weighted conformal",
    ]
    by_label = {row["removed"]: row for row in ablation_rows}
    ablation_rows = [by_label[label] for label in order_removed]

    def triage_mean(model, column):
        if triage is None or len(triage) == 0 or column not in triage.columns:
            return None
        part = triage[(triage.track == "T0_sim_report_0.32") & (triage.model == model) & (triage.split == "temporal")]
        if part.empty or part[column].isna().all():
            return None
        return round(float(part[column].mean()), 3)

    payload = {
        "note": f"Filled from the run in {out.relative_to(ROOT).as_posix()}, not from a hand-typed table. SIMULATED columns are T0. T1 is the Mudumalai temporal test. T3 is the Akita temporal test. miss and verify are the adaptive triage result on T0, evaluated against latent z. Null means that model or component was not run. Ablation deltas use a separate fixed learning rate, not the Optuna-chosen model. HALO-Net v2 is the residual model anchored on a monitor-chosen baseline logit.",
        "label_note": "T0 is SIMULATED. T1 and T3 are real incident labels.",
        "schema": {
            "main": ["model", "t0_roc", "t0_p10", "t1_roc", "t1_ap", "t3_roc", "t3_ece", "miss", "verify"],
            "ablation": ["removed", "d_roc_t0", "d_p10_t0", "d_ap_t1", "d_ece"],
            "t0": "simulator report rate 0.32, temporal test, latent z_true",
            "t1": "Mudumalai temporal test, reported incidents",
            "t3": "Akita temporal test, reported incidents",
            "miss": "adaptive no-alert miss rate on T0 against latent z",
            "verify": "fraction of T0 temporal-test rows sent to verify",
        },
        "triage_fix": {
            "alpha": 0.1,
            "track": "T0_sim_report_0.32",
            "label_note": "SIMULATED",
            "description": "legacy_miss is one threshold from the raw calibration miss rate, applied unchanged to the later test block. static_latent_miss refits that threshold with the finite-sample bound but still does not adapt. latent_miss refits the bound week by week, drops the original calibration block after 8 weeks and 20 positives, and updates alpha with ACI.",
            "logistic_regression": {
                "legacy_miss": triage_mean("logistic_regression", "legacy_miss"),
                "static_latent_miss": triage_mean("logistic_regression", "static_latent_miss"),
                "adaptive_latent_miss": triage_mean("logistic_regression", "latent_miss"),
                "verify_fraction": triage_mean("logistic_regression", "verify_fraction"),
            },
            "halo": {
                "legacy_miss": triage_mean("halo", "legacy_miss"),
                "static_latent_miss": triage_mean("halo", "static_latent_miss"),
                "adaptive_latent_miss": triage_mean("halo", "latent_miss"),
                "verify_fraction": triage_mean("halo", "verify_fraction"),
            },
            "halo_v2": {
                "legacy_miss": triage_mean("halo_v2", "legacy_miss"),
                "static_latent_miss": triage_mean("halo_v2", "static_latent_miss"),
                "adaptive_latent_miss": triage_mean("halo_v2", "latent_miss"),
                "verify_fraction": triage_mean("halo_v2", "verify_fraction"),
            },
        },
        "main": main,
        "ablation": ablation_rows,
    }
    text = json.dumps(payload, indent=2)
    (out / "halo_values.json").write_text(text, encoding="utf-8")
    if write_paper:
        paper = ROOT / "results"
        paper.mkdir(parents=True, exist_ok=True)
        (paper / "halo_values.json").write_text(text, encoding="utf-8")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

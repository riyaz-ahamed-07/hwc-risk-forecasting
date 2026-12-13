"""One entry point: train baselines and neural models, write tables and figures.

Numbers in the README are copied from the CSVs this module writes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import ROOT, load_config
from src.data.features import MODALITY_ORDER, active_feature_columns
from src.data.splits import assign_splits
from src.evaluation.alerts import precision_recall_at_k, uncertainty_flag
from src.evaluation.calibration import (
    expected_calibration_error,
    fit_temperature,
    probabilities_to_logits,
    reliability_table,
    sigmoid,
)
from src.evaluation.metrics import (
    best_f1_threshold,
    binary_metrics,
    brier_score,
    negative_log_likelihood,
)
from src.models.forecaster import HWCRiskForecaster
from src.models.mlp import SingleModalityMLP
from src.preprocessing.pipeline import apply_preprocessor, fit_preprocessor
from src.training.loop import fit_torch_model, mc_dropout_probabilities, predict_logits
from src.training.train import configured_epochs

METRIC_KEYS = ("roc_auc", "pr_auc", "f1", "precision", "recall", "ece", "brier", "nll")


def _score_row(y: np.ndarray, prob: np.ndarray, threshold: float, ece_bins: int) -> dict:
    row = binary_metrics(y, prob, threshold=threshold)
    row["ece"] = expected_calibration_error(y, prob, n_bins=ece_bins)
    row["brier"] = brier_score(y, prob)
    row["nll"] = negative_log_likelihood(y, prob)
    row["threshold"] = float(threshold)
    return row


def _summarise(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, split, metric), part in by_seed.groupby(["model", "split", "metric"], sort=False):
        values = part["value"].to_numpy(dtype=float)
        rows.append(
            {
                "model": model,
                "split": split,
                "metric": metric,
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)) if np.sum(~np.isnan(values)) > 1 else 0.0,
                "n_seeds": int(part["seed"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def _long(records: list[dict]) -> pd.DataFrame:
    rows = []
    for rec in records:
        for metric in METRIC_KEYS:
            rows.append(
                {
                    "model": rec["model"],
                    "split": rec["split"],
                    "seed": rec["seed"],
                    "metric": metric,
                    "value": rec[metric],
                    "threshold": rec["threshold"],
                }
            )
    return pd.DataFrame(rows)


def _label_kind(schema: dict, run_name: str) -> str:
    if schema.get("label_is_synthetic"):
        return "Synthetic conflict labels (not observed HWC incidents)"
    return f"Real incident labels ({run_name})"


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_experiments(config_path: str | None = None, epochs_override: int | None = None) -> Path:
    started = time.time()
    cfg = load_config(config_path)
    epochs = configured_epochs(cfg, epochs_override)
    if epochs < 1:
        raise ValueError("train.epochs must be >= 1")
    if len(cfg["seeds"]) < 5:
        raise ValueError("At least 5 seeds are required")
    torch.set_num_threads(4)
    processed = ROOT / cfg["paths"]["processed_dir"]
    results = ROOT / cfg["paths"]["results_dir"]
    results.mkdir(parents=True, exist_ok=True)
    table_path = processed / "modeling_table.csv"
    if not table_path.exists():
        raise FileNotFoundError(
            f"Missing {table_path}. Run `python scripts/download_data.py --config {config_path or 'experiments/configurations/default.yaml'}` first."
        )
    frame = pd.read_csv(table_path)
    schema = json.loads((processed / "schema.json").read_text(encoding="utf-8"))
    framed = assign_splits(frame, cfg)
    holdout = list(framed.attrs.get("holdout_cells", []))
    groups = active_feature_columns(schema, cfg["modalities"])
    modality_names = [name for name in MODALITY_ORDER if name in groups]
    columns = [col for name in modality_names for col in groups[name]]
    forbidden = [col for col in columns if col.startswith("tw_")]
    if forbidden:
        raise RuntimeError(f"Target-window columns entered the feature matrix: {forbidden}")

    def take(split: str) -> pd.DataFrame:
        return framed.loc[framed["split"] == split].reset_index(drop=True)

    train, val = take("train"), take("val")
    temporal, geographic = take("test_temporal"), take("test_geographic")
    if min(len(train), len(val), len(temporal)) == 0:
        raise RuntimeError("A required split is empty. Check gap_weeks and the series length.")
    if train["label"].nunique() < 2:
        raise RuntimeError("Training split has a single class; the label rule is degenerate.")

    raw = {name: part[columns].to_numpy(dtype=float) for name, part in {
        "train": train, "val": val, "temporal": temporal, "geographic": geographic
    }.items()}
    imputer, scaler = fit_preprocessor(raw["train"])
    matrices = {name: apply_preprocessor(values, imputer, scaler) for name, values in raw.items()}
    labels = {name: part["label"].to_numpy(dtype=int) for name, part in {
        "train": train, "val": val, "temporal": temporal, "geographic": geographic
    }.items()}
    slices: dict[str, slice] = {}
    cursor = 0
    for name in modality_names:
        width = len(groups[name])
        slices[name] = slice(cursor, cursor + width)
        cursor += width

    def pack(matrix: np.ndarray, names: list[str]) -> list[np.ndarray]:
        return [matrix[:, slices[name]] for name in names]

    def block(matrix: np.ndarray, names: list[str]) -> np.ndarray | None:
        present = [name for name in names if name in slices]
        if not present:
            return None
        return np.concatenate([matrix[:, slices[name]] for name in present], axis=1)

    ece_bins = int(cfg["evaluation"]["ece_bins"])
    seeds = [int(s) for s in cfg["seeds"]]
    records: list[dict] = []
    calibration_rows: list[dict] = []
    ablation_rows: list[dict] = []
    ensemble_raw: list[np.ndarray] = []
    ensemble_cal: list[np.ndarray] = []
    curves: dict[str, np.ndarray] = {}
    mc_passes = int(cfg["evaluation"]["mc_dropout_passes"])
    hidden = int(cfg["model"]["fusion_hidden"])
    dropout = float(cfg["model"]["dropout"])
    single_specs = [
        ("mlp_wildlife", ["wildlife"]),
        ("mlp_environment", ["environment"]),
        ("mlp_spatial_history", ["spatial", "historical"]),
    ]

    def remember(model: str, seed: int, split: str, y: np.ndarray, prob: np.ndarray, threshold: float) -> None:
        if len(y) == 0:
            return
        row = _score_row(y, prob, threshold, ece_bins)
        row.update({"model": model, "seed": seed, "split": split})
        records.append(row)

    for seed in seeds:
        print(f"seed {seed}")
        lr = LogisticRegression(
            max_iter=int(cfg["baselines"]["logistic"]["max_iter"]),
            solver="lbfgs",
            alpha=1.0,
        )
        lr.fit(matrices["train"], labels["train"])
        hcfg = cfg["baselines"]["hist_gb"]
        hgb = HistGradientBoostingClassifier(
            max_iter=int(hcfg["max_iter"]),
            max_depth=int(hcfg["max_depth"]),
            learning_rate=float(hcfg["learning_rate"]),
            min_samples_leaf=int(hcfg["min_samples_leaf"]),
            random_state=seed,
            early_stopping=False,
        )
        hgb.fit(matrices["train"], labels["train"])
        for model_name, estimator in (("logistic_regression", lr), ("hist_gradient_boosting", hgb)):
            val_prob = estimator.predict_proba(matrices["val"])[:, 1]
            temperature = fit_temperature(probabilities_to_logits(val_prob), labels["val"])
            val_cal = sigmoid(probabilities_to_logits(val_prob) / temperature)
            threshold = best_f1_threshold(labels["val"], val_cal)
            for split in ("temporal", "geographic"):
                if len(labels[split]) == 0:
                    continue
                prob = estimator.predict_proba(matrices[split])[:, 1]
                raw_prob = prob
                cal_prob = sigmoid(probabilities_to_logits(prob) / temperature)
                remember(model_name, seed, split, labels[split], cal_prob, threshold)
                if split == "temporal":
                    calibration_rows.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "split": split,
                            "temperature": temperature,
                            "ece_before": expected_calibration_error(labels[split], raw_prob, ece_bins),
                            "ece_after": expected_calibration_error(labels[split], cal_prob, ece_bins),
                            "nll_before": negative_log_likelihood(labels[split], raw_prob),
                            "nll_after": negative_log_likelihood(labels[split], cal_prob),
                            "brier_before": brier_score(labels[split], raw_prob),
                            "brier_after": brier_score(labels[split], cal_prob),
                        }
                    )
                    if seed == seeds[0]:
                        curves[model_name] = cal_prob

        for model_name, names in single_specs:
            x_train = block(matrices["train"], names)
            if x_train is None:
                continue
            torch.manual_seed(seed)
            net = SingleModalityMLP(x_train.shape[1], hidden, dropout)
            fit_torch_model(
                net,
                [x_train],
                labels["train"],
                [block(matrices["val"], names)],
                labels["val"],
                epochs=epochs,
                batch_size=int(cfg["train"]["batch_size"]),
                lr=float(cfg["train"]["lr"]),
                weight_decay=float(cfg["train"]["weight_decay"]),
                patience=int(cfg["train"]["early_stopping_patience"]),
                seed=seed,
            )
            val_logits = predict_logits(net, [block(matrices["val"], names)])
            temperature = fit_temperature(val_logits, labels["val"])
            threshold = best_f1_threshold(labels["val"], sigmoid(val_logits / temperature))
            for split in ("temporal", "geographic"):
                if len(labels[split]) == 0:
                    continue
                logits = predict_logits(net, [block(matrices[split], names)])
                raw_prob = sigmoid(logits)
                cal_prob = sigmoid(logits / temperature)
                remember(model_name, seed, split, labels[split], cal_prob, threshold)
                if split == "temporal":
                    calibration_rows.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "split": split,
                            "temperature": temperature,
                            "ece_before": expected_calibration_error(labels[split], raw_prob, ece_bins),
                            "ece_after": expected_calibration_error(labels[split], cal_prob, ece_bins),
                            "nll_before": negative_log_likelihood(labels[split], raw_prob),
                            "nll_after": negative_log_likelihood(labels[split], cal_prob),
                            "brier_before": brier_score(labels[split], raw_prob),
                            "brier_after": brier_score(labels[split], cal_prob),
                        }
                    )
                    if seed == seeds[0]:
                        curves[model_name] = cal_prob

        torch.manual_seed(seed)
        fusion = HWCRiskForecaster(
            input_dims=[slices[name].stop - slices[name].start for name in modality_names],
            emb_dim=int(cfg["model"]["emb_dim"]),
            fusion_hidden=hidden,
            dropout=dropout,
            modality_dropout_p=float(cfg["model"]["modality_dropout_p"]),
        )
        fit_torch_model(
            fusion,
            pack(matrices["train"], modality_names),
            labels["train"],
            pack(matrices["val"], modality_names),
            labels["val"],
            epochs=epochs,
            batch_size=int(cfg["train"]["batch_size"]),
            lr=float(cfg["train"]["lr"]),
            weight_decay=float(cfg["train"]["weight_decay"]),
            patience=int(cfg["train"]["early_stopping_patience"]),
            seed=seed,
        )
        val_logits = predict_logits(fusion, pack(matrices["val"], modality_names))
        temperature = fit_temperature(val_logits, labels["val"])
        threshold = best_f1_threshold(labels["val"], sigmoid(val_logits / temperature))
        temporal_logits = predict_logits(fusion, pack(matrices["temporal"], modality_names))
        temporal_raw = sigmoid(temporal_logits)
        temporal_cal = sigmoid(temporal_logits / temperature)
        ensemble_raw.append(temporal_raw)
        ensemble_cal.append(temporal_cal)
        remember("multimodal_mlp", seed, "temporal", labels["temporal"], temporal_cal, threshold)
        calibration_rows.append(
            {
                "model": "multimodal_mlp",
                "seed": seed,
                "split": "temporal",
                "temperature": temperature,
                "ece_before": expected_calibration_error(labels["temporal"], temporal_raw, ece_bins),
                "ece_after": expected_calibration_error(labels["temporal"], temporal_cal, ece_bins),
                "nll_before": negative_log_likelihood(labels["temporal"], temporal_raw),
                "nll_after": negative_log_likelihood(labels["temporal"], temporal_cal),
                "brier_before": brier_score(labels["temporal"], temporal_raw),
                "brier_after": brier_score(labels["temporal"], temporal_cal),
            }
        )
        if len(geographic):
            geo_logits = predict_logits(fusion, pack(matrices["geographic"], modality_names))
            geo_cal = sigmoid(geo_logits / temperature)
            remember("multimodal_mlp", seed, "geographic", labels["geographic"], geo_cal, threshold)
            calibration_rows.append(
                {
                    "model": "multimodal_mlp",
                    "seed": seed,
                    "split": "geographic",
                    "temperature": temperature,
                    "ece_before": expected_calibration_error(labels["geographic"], sigmoid(geo_logits), ece_bins),
                    "ece_after": expected_calibration_error(labels["geographic"], geo_cal, ece_bins),
                    "nll_before": negative_log_likelihood(labels["geographic"], sigmoid(geo_logits)),
                    "nll_after": negative_log_likelihood(labels["geographic"], geo_cal),
                    "brier_before": brier_score(labels["geographic"], sigmoid(geo_logits)),
                    "brier_after": brier_score(labels["geographic"], geo_cal),
                }
            )
        mc_prob = mc_dropout_probabilities(
            fusion,
            pack(matrices["temporal"], modality_names),
            passes=mc_passes,
            temperature=temperature,
        )
        remember("multimodal_mc_dropout", seed, "temporal", labels["temporal"], mc_prob, threshold)
        for dropped in cfg["evaluation"]["missing_modality_ablations"]:
            dropped = list(dropped)
            val_mask = torch.ones(len(val), len(modality_names))
            te_mask = torch.ones(len(temporal), len(modality_names))
            for name in dropped:
                if name not in modality_names:
                    continue
                index = modality_names.index(name)
                val_mask[:, index] = 0
                te_mask[:, index] = 0
            val_prob = sigmoid(
                predict_logits(fusion, pack(matrices["val"], modality_names), val_mask) / temperature
            )
            ab_threshold = best_f1_threshold(labels["val"], val_prob)
            te_prob = sigmoid(
                predict_logits(fusion, pack(matrices["temporal"], modality_names), te_mask) / temperature
            )
            scored = _score_row(labels["temporal"], te_prob, ab_threshold, ece_bins)
            ablation_rows.append(
                {
                    "model": "multimodal_mlp",
                    "seed": seed,
                    "dropped": "none" if not dropped else "+".join(dropped),
                    "split": "temporal",
                    **{key: scored[key] for key in METRIC_KEYS},
                }
            )

    cal_stack = np.vstack(ensemble_cal)
    raw_stack = np.vstack(ensemble_raw)
    ensemble_prob = cal_stack.mean(axis=0)
    ensemble_std = cal_stack.std(axis=0)
    raw_ensemble = raw_stack.mean(axis=0)
    # Threshold from the mean of per-seed validation probabilities is not stored.
    # Use the mean of the seed-wise temporal thresholds already chosen on validation.
    ensemble_threshold = float(
        np.mean([rec["threshold"] for rec in records if rec["model"] == "multimodal_mlp" and rec["split"] == "temporal"])
    )
    remember("multimodal_ensemble", -1, "temporal", labels["temporal"], ensemble_prob, ensemble_threshold)
    curves["multimodal_ensemble"] = ensemble_prob
    calibration_rows.append(
        {
            "model": "multimodal_ensemble",
            "seed": -1,
            "split": "temporal",
            "temperature": float("nan"),
            "ece_before": expected_calibration_error(labels["temporal"], raw_ensemble, ece_bins),
            "ece_after": expected_calibration_error(labels["temporal"], ensemble_prob, ece_bins),
            "nll_before": negative_log_likelihood(labels["temporal"], raw_ensemble),
            "nll_after": negative_log_likelihood(labels["temporal"], ensemble_prob),
            "brier_before": brier_score(labels["temporal"], raw_ensemble),
            "brier_after": brier_score(labels["temporal"], ensemble_prob),
        }
    )

    by_seed = _long(records)
    summary = _summarise(by_seed)
    calibration = pd.DataFrame(calibration_rows)
    ablation = pd.DataFrame(ablation_rows)
    by_seed.to_csv(results / "metrics_by_seed.csv", index=False)
    summary.to_csv(results / "metrics_summary.csv", index=False)
    calibration.to_csv(results / "calibration_by_seed.csv", index=False)
    if len(calibration):
        cal_summary = (
            calibration.groupby(["model", "split"], as_index=False)
            .agg(
                temperature_mean=("temperature", "mean"),
                ece_before_mean=("ece_before", "mean"),
                ece_before_std=("ece_before", "std"),
                ece_after_mean=("ece_after", "mean"),
                ece_after_std=("ece_after", "std"),
                nll_before_mean=("nll_before", "mean"),
                nll_before_std=("nll_before", "std"),
                nll_after_mean=("nll_after", "mean"),
                nll_after_std=("nll_after", "std"),
                brier_before_mean=("brier_before", "mean"),
                brier_after_mean=("brier_after", "mean"),
                n_seeds=("seed", "nunique"),
            )
        )
        for col in cal_summary.columns:
            if col.endswith("_std"):
                cal_summary[col] = cal_summary[col].fillna(0.0)
        cal_summary.to_csv(results / "calibration_summary.csv", index=False)
    if len(ablation):
        ablation.to_csv(results / "ablation_by_seed.csv", index=False)
        long_ab = []
        for (dropped, metric), part in _ablation_long(ablation).groupby(["dropped", "metric"]):
            values = part["value"].to_numpy(dtype=float)
            long_ab.append(
                {
                    "dropped": dropped,
                    "metric": metric,
                    "mean": float(np.nanmean(values)),
                    "std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
                    "n_seeds": int(part["seed"].nunique()),
                }
            )
        pd.DataFrame(long_ab).to_csv(results / "ablation_summary.csv", index=False)

    shift_rows = []
    for model in summary["model"].unique():
        for metric in ("roc_auc", "pr_auc", "ece", "brier"):
            row = {"model": model, "metric": metric}
            for split in ("temporal", "geographic"):
                part = summary[(summary["model"] == model) & (summary["split"] == split) & (summary["metric"] == metric)]
                if len(part):
                    row[f"{split}_mean"] = float(part["mean"].iloc[0])
                    row[f"{split}_std"] = float(part["std"].iloc[0])
                else:
                    row[f"{split}_mean"] = np.nan
                    row[f"{split}_std"] = np.nan
            shift_rows.append(row)
    pd.DataFrame(shift_rows).to_csv(results / "shift_summary.csv", index=False)

    alert_rows = []
    flag = uncertainty_flag(ensemble_std, float(cfg["alerts"]["uncertainty_quantile"]))
    positive_total = int(labels["temporal"].sum())
    for k in cfg["alerts"]["k"]:
        full = precision_recall_at_k(labels["temporal"], ensemble_prob, int(k))
        kept = ~flag
        low = precision_recall_at_k(
            labels["temporal"][kept],
            ensemble_prob[kept],
            int(k),
            positive_total=positive_total,
        )
        order = np.argsort(-ensemble_prob, kind="mergesort")[: full["k"]]
        alert_rows.append(
            {
                "k": full["k"],
                "precision_at_k": full["precision_at_k"],
                "recall_at_k": full["recall_at_k"],
                "precision_at_k_low_uncertainty": low["precision_at_k"],
                "recall_at_k_low_uncertainty": low["recall_at_k"],
                "fraction_of_topk_flagged": float(flag[order].mean()) if len(order) else np.nan,
                "n_flagged": int(flag.sum()),
                "n_test": int(len(labels["temporal"])),
                "uncertainty": "ensemble_std",
                "uncertainty_quantile": float(cfg["alerts"]["uncertainty_quantile"]),
                "label_is_synthetic": bool(schema.get("label_is_synthetic")),
            }
        )
    pd.DataFrame(alert_rows).to_csv(results / "alerts_precision_at_k.csv", index=False)
    reliability_table(labels["temporal"], ensemble_prob, ece_bins).to_csv(
        results / "reliability_bins.csv", index=False
    )
    _write_figures(
        results,
        labels["temporal"],
        curves,
        ensemble_prob,
        raw_ensemble,
        summary,
        ablation,
        alert_rows,
        framed,
        _label_kind(schema, cfg["run_name"]),
        ece_bins,
        bool(len(geographic)),
    )
    split_counts = {name: int((framed["split"] == name).sum()) for name in sorted(framed["split"].unique())}
    manifest = {
        "run_name": cfg["run_name"],
        "label_source": schema.get("label_source"),
        "label_is_synthetic": bool(schema.get("label_is_synthetic")),
        "n_rows": int(schema.get("n_rows", len(frame))),
        "n_cells": int(schema.get("n_cells", frame["cell_id"].nunique())),
        "n_positive": int(schema.get("n_positive", frame["label"].sum())),
        "positive_rate": float(schema.get("positive_rate", frame["label"].mean())),
        "week_min": schema.get("week_min"),
        "week_max": schema.get("week_max"),
        "species": schema.get("species"),
        "epochs": epochs,
        "seeds": seeds,
        "split_counts": split_counts,
        "holdout_cells": holdout,
        "elapsed_seconds": round(time.time() - started, 1),
        "scaler_mean_fitted_on": "train",
        "temperature_fitted_on": "validation",
    }
    (results / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    used = dict(cfg)
    used["train"] = dict(cfg["train"])
    used["train"]["epochs_ran_max"] = epochs
    (results / "config_used.json").write_text(json.dumps(used, indent=2), encoding="utf-8")
    print(f"Wrote results to {results} in {manifest['elapsed_seconds']}s")
    return results


def _ablation_long(ablation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rec in ablation.to_dict(orient="records"):
        for metric in METRIC_KEYS:
            rows.append(
                {
                    "dropped": rec["dropped"],
                    "seed": rec["seed"],
                    "metric": metric,
                    "value": rec[metric],
                }
            )
    return pd.DataFrame(rows)


def _write_figures(
    results: Path,
    y: np.ndarray,
    curves: dict[str, np.ndarray],
    ensemble_prob: np.ndarray,
    raw_ensemble: np.ndarray,
    summary: pd.DataFrame,
    ablation: pd.DataFrame,
    alert_rows: list[dict],
    framed: pd.DataFrame,
    kind: str,
    ece_bins: int,
    has_geo: bool,
) -> None:
    if len(np.unique(y)) > 1:
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        for name, prob in curves.items():
            fpr, tpr, _ = roc_curve(y, prob)
            ax.plot(fpr, tpr, label=name)
        ax.plot([0, 1], [0, 1], color="0.6", lw=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC on the temporal test\n{kind}")
        ax.legend(fontsize=7)
        _save(fig, results / "roc_temporal.png")

        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        for name, prob in curves.items():
            precision, recall, _ = precision_recall_curve(y, prob)
            ax.plot(recall, precision, label=name)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision–recall on the temporal test\n{kind}")
        ax.legend(fontsize=7)
        _save(fig, results / "pr_temporal.png")

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for label, prob in (("before temperature scaling", raw_ensemble), ("after temperature scaling", ensemble_prob)):
        table = reliability_table(y, prob, ece_bins)
        ok = table["n"] > 0
        ax.plot(table.loc[ok, "confidence"], table.loc[ok, "accuracy"], marker="o", label=label)
    ax.plot([0, 1], [0, 1], color="0.6", lw=1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Reliability of the multimodal ensemble\n{kind}")
    ax.legend(fontsize=8)
    _save(fig, results / "reliability_temporal.png")

    if len(ablation):
        ab = _ablation_long(ablation)
        part = ab[ab["metric"] == "pr_auc"]
        means = part.groupby("dropped")["value"].mean()
        stds = part.groupby("dropped")["value"].std().fillna(0)
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.bar(means.index.astype(str), means.values, yerr=stds.values, color="#3d6b4f")
        ax.set_ylabel("PR-AUC")
        ax.set_xlabel("Modality dropped at test time")
        ax.set_title(f"Missing-modality ablation, temporal test\n{kind}")
        ax.tick_params(axis="x", rotation=20)
        _save(fig, results / "ablation_pr_auc.png")

    part = summary[(summary["metric"] == "roc_auc") & (summary["model"] != "multimodal_mc_dropout")]
    if len(part):
        models = list(dict.fromkeys(part["model"]))
        x = np.arange(len(models))
        temporal_means = [
            float(part[(part["model"] == m) & (part["split"] == "temporal")]["mean"].iloc[0])
            if ((part["model"] == m) & (part["split"] == "temporal")).any()
            else np.nan
            for m in models
        ]
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        width = 0.35 if has_geo else 0.6
        ax.bar(x - (width / 2 if has_geo else 0), temporal_means, width, label="temporal hold-out")
        if has_geo:
            geo_means = [
                float(part[(part["model"] == m) & (part["split"] == "geographic")]["mean"].iloc[0])
                if ((part["model"] == m) & (part["split"] == "geographic")).any()
                else np.nan
                for m in models
            ]
            ax.bar(x + width / 2, geo_means, width, label="geographic hold-out")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0, 1)
        ax.set_title(f"Temporal vs geographic shift\n{kind}")
        ax.legend(fontsize=8)
        _save(fig, results / "shift_roc_auc.png")

    if alert_rows:
        ks = [row["k"] for row in alert_rows]
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        ax.plot(ks, [row["precision_at_k"] for row in alert_rows], marker="o", label="all alerts")
        ax.plot(
            ks,
            [row["precision_at_k_low_uncertainty"] for row in alert_rows],
            marker="o",
            label="high-uncertainty cases removed",
        )
        ax.set_xlabel("Review budget k")
        ax.set_ylabel("Precision@k")
        ax.set_title(f"Alert ranking by calibrated ensemble risk\n{kind}")
        ax.legend(fontsize=8)
        _save(fig, results / "alerts_precision_at_k.png")

    months = pd.to_datetime(framed["week_start"]).dt.month
    rate = framed.assign(month=months).groupby("month")["label"].mean()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.bar(rate.index.astype(int), rate.values, color="#8c5a2b")
    ax.set_xlabel("Month of the target week")
    ax.set_ylabel("Positive rate")
    ax.set_title(f"Label rate by month\n{kind}")
    _save(fig, results / "label_rate_by_month.png")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run HWC risk experiments")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_experiments(args.config, epochs_override=args.epochs)


if __name__ == "__main__":
    main()

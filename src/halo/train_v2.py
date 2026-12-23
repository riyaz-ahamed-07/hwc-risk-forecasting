"""Fit HALO-Net v2 with minibatches, a monitor gate, ensembling, and temperature."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src.evaluation.calibration import fit_temperature, probabilities_to_logits, sigmoid
from src.halo.baselines import fit_lightgbm, fit_logistic
from src.halo.benchmark import TREE_COLS
from src.halo.model_v2 import HaloNetV2
from src.halo.train import RunningScaler


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, p))


def _bce(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _selection_score(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(np.asarray(y).astype(int))) < 2:
        return -_bce(y, p)
    return _auc(y, p)


def _as_logit(prob: np.ndarray) -> np.ndarray:
    return probabilities_to_logits(np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6))


def choose_anchor(
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    monitor: np.ndarray,
    *,
    lr_alpha: float,
    lgb_params: dict | None,
    seed: int,
) -> tuple[np.ndarray, str, dict]:
    """Pick the logistic logit, or a logistic plus LightGBM blend, on monitor rows only."""
    logistic = fit_logistic(x[train], y[train], alpha=float(lr_alpha))
    lr_logit = np.asarray(logistic.decision_function(x), dtype=float)
    fitted = {"logistic": logistic, "lightgbm": None}
    if not monitor.any() or len(np.unique(y[monitor])) < 2:
        return lr_logit, "logistic", fitted
    best_name = "logistic"
    best_logit = lr_logit
    best_score = _selection_score(y[monitor], sigmoid(lr_logit[monitor]))
    if lgb_params:
        booster = fit_lightgbm(x[train], y[train], seed, **lgb_params)
        fitted["lightgbm"] = booster
        lgb_logit = np.asarray(booster.predict(x, raw_score=True), dtype=float)
        blend = 0.5 * (lr_logit + lgb_logit)
        blend_score = _selection_score(y[monitor], sigmoid(blend[monitor]))
        if blend_score > best_score + 1e-6:
            best_name = "logistic_lightgbm"
            best_logit = blend
            best_score = blend_score
        lgb_score = _selection_score(y[monitor], sigmoid(lgb_logit[monitor]))
        if lgb_score > best_score + 1e-6:
            best_name = "lightgbm"
            best_logit = lgb_logit
    return best_logit, best_name, fitted


def _feature_matrix(frame, scaler: RunningScaler | None = None):
    cols = [c for c in TREE_COLS if c in frame.columns]
    raw = frame[cols].to_numpy(dtype=float)
    train = frame["split"].to_numpy() == "train"
    if scaler is None:
        scaler = RunningScaler().fit(raw[train])
    return scaler.transform(raw), scaler, cols


def _train_member(
    features: np.ndarray,
    anchor: np.ndarray,
    hist_own: np.ndarray,
    hist_nbr: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    monitor: np.ndarray,
    *,
    d_model: int,
    lr: float,
    epochs: int,
    patience: int,
    batch_size: int,
    dropout: float,
    seed: int,
    use_stpp: bool,
) -> tuple[HaloNetV2, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HaloNetV2(features.shape[1], d_model=d_model, dropout=dropout, use_stpp=use_stpp).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    x_t = torch.from_numpy(features.astype(np.float32)).to(device)
    a_t = torch.from_numpy(anchor.astype(np.float32)).to(device)
    own_t = torch.from_numpy(hist_own.astype(np.float32)).to(device)
    nbr_t = torch.from_numpy(hist_nbr.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y.astype(np.float32)).to(device)
    train_idx = np.where(train)[0]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    wait = 0
    batch_size = max(16, int(batch_size))
    for _ in range(int(epochs)):
        model.train()
        rng.shuffle(train_idx)
        for start in range(0, len(train_idx), batch_size):
            batch = train_idx[start : start + batch_size]
            if len(batch) == 0:
                continue
            idx = torch.as_tensor(batch, device=device)
            opt.zero_grad()
            logit = model(x_t[idx], a_t[idx], own_t[idx], nbr_t[idx])
            loss = loss_fn(logit, y_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            if monitor.any():
                mon = torch.as_tensor(np.where(monitor)[0], device=device)
                val_logit = model(x_t[mon], a_t[mon], own_t[mon], nbr_t[mon])
                val_loss = float(loss_fn(val_logit, y_t[mon]).item())
            else:
                val_loss = float("inf")
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        residual = model.residual_logit(x_t, own_t, nbr_t).detach().cpu().numpy()
    return model, residual.astype(np.float64)


def choose_gate(anchor: np.ndarray, residual: np.ndarray, y: np.ndarray, monitor: np.ndarray) -> float:
    """Keep the residual only when a monitor-set gate beats the anchor."""
    if not monitor.any():
        return 0.0
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    best_gate = 0.0
    best_score = _selection_score(y[monitor], sigmoid(anchor[monitor]))
    for gate in grid[1:]:
        score = _selection_score(y[monitor], sigmoid(anchor[monitor] + gate * residual[monitor]))
        if score > best_score + 1e-6:
            best_score = score
            best_gate = float(gate)
    return best_gate


def fit_halo_v2(
    frame,
    *,
    epochs: int,
    patience: int,
    lr: float,
    seed: int,
    d_model: int = 64,
    batch_size: int = 256,
    dropout: float = 0.1,
    members: int = 3,
    lr_alpha: float = 1.0,
    lgb_params: dict | None = None,
    use_stpp: bool = True,
    flags: dict | None = None,
) -> dict:
    """Fit the residual model. Gate, anchor, and temperature use train/monitor only."""
    flags = flags or {}
    work = frame.reset_index(drop=True)
    train = work["split"].to_numpy() == "train"
    monitor = work["split"].to_numpy() == "monitor"
    if not monitor.any():
        monitor = work["split"].to_numpy() == "val"
    y = work["y"].to_numpy(dtype=int)
    x, scaler, cols = _feature_matrix(work)
    hist_own = np.nan_to_num(work["hist_y_decay"].to_numpy(dtype=np.float32), nan=0.0) if "hist_y_decay" in work.columns else np.zeros(len(work), dtype=np.float32)
    hist_nbr = np.nan_to_num(work["nbr_hist_decay"].to_numpy(dtype=np.float32), nan=0.0) if "nbr_hist_decay" in work.columns else np.zeros(len(work), dtype=np.float32)
    use_stpp = bool(flags.get("use_stpp", use_stpp))
    use_residual = bool(flags.get("use_residual", True))
    anchor, anchor_name, _ = choose_anchor(
        x, y, train, monitor, lr_alpha=lr_alpha, lgb_params=lgb_params, seed=seed
    )
    features = np.concatenate([x, anchor[:, None].astype(np.float32)], axis=1)
    member_residuals = []
    n_members = 1 if not use_residual else max(1, int(members))
    if use_residual and train.any() and len(np.unique(y[train])) > 1:
        for member in range(n_members):
            _, residual = _train_member(
                features,
                anchor,
                hist_own,
                hist_nbr,
                y,
                train,
                monitor,
                d_model=int(d_model),
                lr=float(lr),
                epochs=int(epochs),
                patience=int(patience),
                batch_size=int(batch_size),
                dropout=float(dropout),
                seed=int(seed) + 17 * member,
                use_stpp=use_stpp,
            )
            member_residuals.append(residual)
    if member_residuals:
        residual = np.mean(member_residuals, axis=0)
        uncertainty = np.std(member_residuals, axis=0) if len(member_residuals) > 1 else np.zeros(len(work))
    else:
        residual = np.zeros(len(work), dtype=float)
        uncertainty = np.zeros(len(work), dtype=float)
    gate = 0.0 if not use_residual else choose_gate(anchor, residual, y, monitor)
    logit = anchor + gate * residual
    temperature = 1.0
    if monitor.any() and len(np.unique(y[monitor])) > 1:
        temperature = fit_temperature(logit[monitor], y[monitor])
    calibrated = sigmoid(logit / max(temperature, 1e-3))
    raw = sigmoid(logit)
    return {
        "psi": calibrated,
        "p_obs": calibrated,
        "rho": None,
        "raw": raw,
        "uncertainty": uncertainty,
        "gate": float(gate),
        "anchor": anchor_name,
        "temperature": float(temperature),
        "scaler": scaler,
        "feature_cols": cols,
        "anchor_logit": anchor,
        "residual": residual,
    }

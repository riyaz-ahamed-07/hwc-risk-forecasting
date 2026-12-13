"""Fit and score HALO-Net one week at a time so the graph step stays small."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.halo.model import HaloNet
from src.halo.simulator_v2 import grid_neighbors


def focal_bce(pred: torch.Tensor, target: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    pred = pred.clamp(1e-6, 1.0 - 1e-6)
    ce = -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))
    pt = target * pred + (1.0 - target) * (1.0 - pred)
    return ((1.0 - pt) ** gamma * ce).mean()


def poisson_group_nll(pred: torch.Tensor, target: torch.Tensor, groups: np.ndarray) -> torch.Tensor:
    loss = pred.new_zeros(())
    n = 0
    for group in np.unique(groups):
        mask = torch.as_tensor(groups == group, device=pred.device)
        rate = pred[mask].sum().clamp(min=1e-6)
        count = target[mask].sum()
        loss = loss + rate - count * torch.log(rate)
        n += 1
    return loss / max(n, 1)


class RunningScaler:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "RunningScaler":
        self.mean_ = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        self.mean_ = np.where(np.isnan(self.mean_), 0.0, self.mean_)
        self.std_ = np.where((std < 1e-6) | np.isnan(std), 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(x), self.mean_, x)
        return ((filled - self.mean_) / self.std_).astype(np.float32)


def fit_halo(
    frame,
    modality_cols: list[list[str]],
    report_cols: list[str],
    *,
    epochs: int,
    patience: int,
    lr: float,
    seed: int,
    flags: dict,
    gamma: float = 1.0,
    aggregate_weight: float = 0.05,
    region_col: str | None = None,
) -> tuple[HaloNet, RunningScaler, dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    work = frame.reset_index(drop=True)
    train = work["split"].to_numpy() == "train"
    val = work["split"].to_numpy() == "monitor" if (work["split"] == "monitor").any() else work["split"].to_numpy() == "val"
    scaler = RunningScaler().fit(work.loc[train, sum(modality_cols, [])].to_numpy(dtype=float))
    arrays = []
    cursor = 0
    flat_cols = sum(modality_cols, [])
    scaled = scaler.transform(work[flat_cols].to_numpy(dtype=float))
    for cols in modality_cols:
        arrays.append(scaled[:, cursor : cursor + len(cols)])
        cursor += len(cols)
    report = RunningScaler().fit(work.loc[train, report_cols].to_numpy(dtype=float)).transform(
        work[report_cols].to_numpy(dtype=float)
    )
    # Refit report scaler properly
    report_scaler = RunningScaler().fit(work.loc[train, report_cols].to_numpy(dtype=float))
    report = report_scaler.transform(work[report_cols].to_numpy(dtype=float))
    hist_own = np.nan_to_num(work["hist_y_decay"].to_numpy(dtype=np.float32), nan=0.0)
    hist_nbr = np.nan_to_num(work["nbr_hist_decay"].to_numpy(dtype=np.float32), nan=0.0)
    y = work["y"].to_numpy(dtype=np.float32)
    masks = []
    for cols in modality_cols:
        if cols[0] == "wildlife_observed":
            masks.append(work["wildlife_observed"].to_numpy(dtype=np.float32))
        else:
            observed = np.isfinite(work[cols[0]].to_numpy(dtype=float)).astype(np.float32)
            masks.append(observed)
    mask = np.stack(masks, axis=1)
    neighbors = grid_neighbors(sorted(work["cell_id"].astype(str).unique()))
    regions = work[region_col].astype(str).to_numpy() if region_col and region_col in work.columns else np.array(["one"] * len(work))
    region_names = sorted(set(regions[train].tolist()))
    region_index = {name: i for i, name in enumerate(region_names)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HaloNet(
        modality_dims=[len(cols) for cols in modality_cols],
        report_dim=len(report_cols),
        n_regions=max(2, len(region_names)),
        use_stpp=flags.get("use_stpp", True),
        use_reporting=flags.get("use_reporting", True),
        use_mmoe=flags.get("use_mmoe", True),
        use_moddrop=flags.get("use_moddrop", True),
        use_graph=flags.get("use_graph", True),
        use_dann=flags.get("use_dann", True),
        use_aux=flags.get("use_aux", True),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    weeks = pd_timestamp(work["week_start"])
    cells = work["cell_id"].astype(str).to_numpy()
    groups = work["week_start"].astype(str).str.slice(0, 4).to_numpy()
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    wait = 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        pred = _run_weeks(model, arrays, mask, hist_own, hist_nbr, report, cells, weeks, neighbors, train)
        target = torch.from_numpy(y[train]).to(device)
        loss = focal_bce(pred["p_obs"], target, gamma=gamma if flags.get("use_focal", True) else 0.0)
        if flags.get("use_aux", True):
            loss = loss + 0.1 * nn.functional.mse_loss(pred["aux"], torch.from_numpy(hist_own[train]).to(device))
        if flags.get("use_dann", True) and len(region_names) > 1:
            domain_y = torch.tensor([region_index.get(r, 0) for r in regions[train]], dtype=torch.long, device=device)
            loss = loss + 0.1 * nn.functional.cross_entropy(pred["domain_logits"], domain_y)
        if flags.get("use_aggregate", True):
            loss = loss + aggregate_weight * poisson_group_nll(pred["p_obs"], target, groups[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            if val.any():
                val_pred = _run_weeks(model, arrays, mask, hist_own, hist_nbr, report, cells, weeks, neighbors, val)
                val_loss = float(focal_bce(val_pred["p_obs"], torch.from_numpy(y[val]).to(device), gamma=0.0).item())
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
        full = _run_weeks(model, arrays, mask, hist_own, hist_nbr, report, cells, weeks, neighbors, np.ones(len(work), dtype=bool))
    out = {key: full[key].detach().cpu().numpy() for key in ("psi", "rho", "p_obs")}
    return model, scaler, out


def pd_timestamp(values):
    import pandas as pd
    return pd.to_datetime(values).astype(str).to_numpy()


def _run_weeks(model, arrays, mask, hist_own, hist_nbr, report, cells, weeks, neighbors, selected) -> dict[str, torch.Tensor]:
    device = next(model.parameters()).device
    chosen = np.where(selected)[0]
    buckets: dict[str, list[int]] = {}
    for row in chosen:
        buckets.setdefault(str(weeks[row]), []).append(int(row))
    pieces = {key: [] for key in ("psi", "rho", "p_obs", "aux", "domain_logits")}
    order = []
    for week, rows in buckets.items():
        mods = [torch.from_numpy(arr[rows]).to(device) for arr in arrays]
        out = model.forward_week(
            mods,
            torch.from_numpy(mask[rows]).to(device),
            torch.from_numpy(hist_own[rows, None]).to(device),
            torch.from_numpy(hist_nbr[rows, None]).to(device),
            torch.from_numpy(report[rows]).to(device),
            [str(cells[i]) for i in rows],
            neighbors,
        )
        for key in pieces:
            pieces[key].append(out[key])
        order.extend(rows)
    stacked = {key: torch.cat(values, dim=0) for key, values in pieces.items()}
    # Restore the selected-row order (week grouping permutes it).
    inverse = np.argsort(np.array(order))
    return {key: value[torch.as_tensor(inverse)] for key, value in stacked.items()}

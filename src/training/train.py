"""Training loop for HWCRiskForecaster (demo synthetic path by default)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.data.loaders import build_demo_batch
from src.models.forecaster import HWCRiskForecaster


def _batch_to_tensors(batch: dict) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(batch["wildlife"]),
        torch.from_numpy(batch["environment"]),
        torch.from_numpy(batch["spatial"]),
        torch.from_numpy(batch["historical"]),
        torch.from_numpy(batch["label"]),
    )


def train_demo(config_path: str | None = None, epochs: int | None = None) -> Path:
    cfg = load_config(config_path)
    mcfg = cfg["model"]
    tcfg = cfg["train"]
    n_epochs = epochs if epochs is not None else min(int(tcfg["epochs"]), 5)

    torch.manual_seed(int(cfg.get("seed", 42)))
    batch = build_demo_batch(
        batch_size=256,
        wildlife_dim=mcfg["wildlife_dim"],
        environment_dim=mcfg["environment_dim"],
        spatial_dim=mcfg["spatial_dim"],
        historical_dim=mcfg["historical_dim"],
        seed=int(cfg.get("seed", 42)),
    )
    w, e, s, h, y = _batch_to_tensors(batch)
    ds = TensorDataset(w, e, s, h, y)
    loader = DataLoader(ds, batch_size=int(tcfg["batch_size"]), shuffle=True)

    model = HWCRiskForecaster(
        wildlife_dim=mcfg["wildlife_dim"],
        environment_dim=mcfg["environment_dim"],
        spatial_dim=mcfg["spatial_dim"],
        historical_dim=mcfg["historical_dim"],
        fusion_hidden=mcfg["fusion_hidden"],
        dropout=mcfg["dropout"],
        modality_dropout_p=mcfg.get("modality_dropout_p", 0.0),
    )
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(n_epochs):
        losses = []
        for bw, be, bs, bh, by in loader:
            opt.zero_grad()
            logits = model(bw, be, bs, bh)
            loss = criterion(logits, by)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"epoch={epoch+1}/{n_epochs} loss={float(np.mean(losses)):.4f}")

    out = Path("experiments") / "results" / "demo_forecaster.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg}, out)
    print(f"saved {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HWC risk forecaster")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    train_demo(args.config, args.epochs)


if __name__ == "__main__":
    main()

"""Inference entrypoint — demo mode produces schema-valid risk scores."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import torch

from src.config import load_config
from src.data.loaders import build_demo_batch
from src.models.forecaster import HWCRiskForecaster
from src.preprocessing.pipeline import apply_modality_mask, normalise_features


def predict_demo(config_path: str | None = None) -> dict[str, Any]:
    """Schema smoke test on Gaussian noise. This is not the research experiment."""
    cfg = load_config(config_path)
    mcfg = cfg["model"]
    dims = (8, 4, 4, 4)
    batch = build_demo_batch(
        batch_size=4,
        wildlife_dim=dims[0],
        environment_dim=dims[1],
        spatial_dim=dims[2],
        historical_dim=dims[3],
        seed=int(cfg.get("seed", 42)),
    )
    features = {
        "wildlife": normalise_features(batch["wildlife"]),
        "environment": normalise_features(batch["environment"]),
        "spatial": normalise_features(batch["spatial"]),
        "historical": normalise_features(batch["historical"]),
    }
    features = apply_modality_mask(features, batch["modality_mask"])

    model = HWCRiskForecaster(
        wildlife_dim=dims[0],
        environment_dim=dims[1],
        spatial_dim=dims[2],
        historical_dim=dims[3],
        emb_dim=int(mcfg["emb_dim"]),
        fusion_hidden=int(mcfg["fusion_hidden"]),
        dropout=0.0,
        modality_dropout_p=0.0,
    )
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(features["wildlife"]),
            torch.from_numpy(features["environment"]),
            torch.from_numpy(features["spatial"]),
            torch.from_numpy(features["historical"]),
        )
        probs = torch.sigmoid(logits).numpy()

    return {
        "risk_scores": probs.tolist(),
        "n_samples": int(len(probs)),
        "schema": ["risk_score ∈ [0,1] per sample"],
        "note": "Smoke test on Gaussian noise. Research runs use python -m src.experiments.run.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Run synthetic smoke inference")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    if not args.demo:
        parser.error("Currently only --demo is supported until aligned data is placed in data/.")
    result = predict_demo(args.config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

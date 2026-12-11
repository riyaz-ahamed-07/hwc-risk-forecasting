"""Dataset loading and demo batch generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ROOT


def load_aligned_records(data_dir: str | Path | None = None) -> pd.DataFrame:
    """
    Load a pre-aligned multimodal table if present.

    Expected file: data/aligned_samples.csv with columns for each modality
    feature block and a binary `label` column.
    """
    base = Path(data_dir) if data_dir else ROOT / "data"
    path = base / "aligned_samples.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Place an aligned CSV or run with --demo."
        )
    return pd.read_csv(path)


def build_demo_batch(
    batch_size: int = 8,
    wildlife_dim: int = 32,
    environment_dim: int = 16,
    spatial_dim: int = 16,
    historical_dim: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthetic multimodal batch for smoke tests and demos (not real HWC data)."""
    rng = np.random.default_rng(seed)
    return {
        "wildlife": rng.normal(size=(batch_size, wildlife_dim)).astype(np.float32),
        "environment": rng.normal(size=(batch_size, environment_dim)).astype(np.float32),
        "spatial": rng.normal(size=(batch_size, spatial_dim)).astype(np.float32),
        "historical": rng.normal(size=(batch_size, historical_dim)).astype(np.float32),
        "modality_mask": np.ones((batch_size, 4), dtype=np.float32),
        "label": rng.integers(0, 2, size=(batch_size,)).astype(np.float32),
    }

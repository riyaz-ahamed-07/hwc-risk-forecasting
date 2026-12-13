"""Preprocessing: normalisation and missing-modality masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PreprocessConfig:
    eps: float = 1e-6


def normalise_features(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-feature z-score; safe for constant columns."""
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return ((x - mean) / std).astype(np.float32)


def apply_modality_mask(
    features: dict[str, np.ndarray],
    mask: np.ndarray,
    order: tuple[str, ...] = ("wildlife", "environment", "spatial", "historical"),
) -> dict[str, np.ndarray]:
    """
    Zero out modalities marked missing in `mask` (batch, n_modalities).
    mask[..., i] == 0 means modality `order[i]` is unavailable.
    """
    out = {}
    for i, name in enumerate(order):
        if name not in features:
            continue
        m = mask[:, i : i + 1]
        out[name] = features[name] * m
    return out

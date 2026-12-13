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


class MedianImputer:
    """Column medians fitted on one matrix. All-NaN columns become 0."""

    def __init__(self) -> None:
        self.median_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "MedianImputer":
        x = np.asarray(x, dtype=np.float64)
        with np.errstate(all="ignore"):
            med = np.nanmedian(x, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        self.median_ = med.astype(np.float64)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.median_ is None:
            raise RuntimeError("MedianImputer is not fit")
        out = np.array(np.asarray(x, dtype=np.float64), copy=True)
        missing = np.isnan(out)
        if missing.any():
            rows, cols = np.where(missing)
            out[rows, cols] = self.median_[cols]
        return out


class FeatureScaler:
    """Z-score using training mean and std. Constant columns use std 1."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "FeatureScaler":
        x = np.asarray(x, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.std_ = np.where(std < self.eps, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler is not fit")
        x = np.asarray(x, dtype=np.float64)
        return ((x - self.mean_) / self.std_).astype(np.float32)


def fit_preprocessor(train_x: np.ndarray) -> tuple[MedianImputer, FeatureScaler]:
    imputer = MedianImputer().fit(train_x)
    scaler = FeatureScaler().fit(imputer.transform(train_x))
    return imputer, scaler


def apply_preprocessor(
    x: np.ndarray, imputer: MedianImputer, scaler: FeatureScaler
) -> np.ndarray:
    return scaler.transform(imputer.transform(x))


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

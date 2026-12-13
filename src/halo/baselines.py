"""Baselines that share the HALO feature matrix."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


def persistence_scores(hist_decay: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(hist_decay, dtype=float), nan=0.0)


def hotspot_scores(hist_decay: np.ndarray, nbr_decay: np.ndarray) -> np.ndarray:
    return 0.7 * persistence_scores(hist_decay) + 0.3 * np.nan_to_num(np.asarray(nbr_decay, dtype=float), nan=0.0)


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0) -> LogisticRegression:
    model = LogisticRegression(max_iter=400, solver="lbfgs", alpha=float(alpha))
    model.fit(x_train, y_train)
    return model


def fit_lightgbm(x_train: np.ndarray, y_train: np.ndarray, seed: int, **overrides) -> LGBMClassifier:
    params = dict(
        n_estimators=80,
        learning_rate=0.08,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        verbose=-1,
    )
    params.update(overrides)
    model = LGBMClassifier(**params)
    model.fit(x_train, y_train)
    return model


def fit_xgboost(x_train: np.ndarray, y_train: np.ndarray, seed: int, **overrides) -> XGBClassifier:
    pos = max(1.0, float((y_train == 0).sum()) / max(1.0, float((y_train == 1).sum())))
    params = dict(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=pos,
        random_state=seed,
        n_jobs=2,
        verbosity=0,
    )
    params.update(overrides)
    model = XGBClassifier(**params)
    model.fit(x_train, y_train)
    return model


class FTTransformer(nn.Module):
    """One-layer feature tokenizer, a compact FT-Transformer baseline."""

    def __init__(self, n_features: int, d_model: int = 32) -> None:
        super().__init__()
        self.token = nn.Linear(1, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.token(x.unsqueeze(-1))
        cls = self.cls.expand(x.shape[0], -1, -1)
        hidden = self.encoder(torch.cat([cls, tok], dim=1))
        return torch.sigmoid(self.head(hidden[:, 0]).squeeze(-1))


class STGCNStyle(nn.Module):
    """Temporal convolution plus a neighbour residual. A compact STGCN-style baseline."""

    def __init__(self, n_features: int, d_model: int = 32) -> None:
        super().__init__()
        self.temporal = nn.Sequential(nn.Linear(n_features, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.spatial = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, nbr_hist: torch.Tensor) -> torch.Tensor:
        hidden = self.temporal(x)
        hidden = hidden + self.spatial(hidden) * nbr_hist.unsqueeze(-1)
        return torch.sigmoid(self.head(hidden).squeeze(-1))

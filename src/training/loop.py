"""Small CPU training loop with early stopping on validation loss."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from src.evaluation.calibration import sigmoid


def _as_tensors(arrays: list[np.ndarray]) -> list[torch.Tensor]:
    return [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in arrays]


def predict_logits(
    model: nn.Module,
    arrays: list[np.ndarray],
    mask: torch.Tensor | None = None,
) -> np.ndarray:
    model.eval()
    tensors = _as_tensors(arrays)
    with torch.no_grad():
        if mask is None:
            logits = model(*tensors)
        else:
            logits = model(*tensors, mask=mask)
    return logits.detach().cpu().numpy().astype(np.float64)


def _bce(model: nn.Module, arrays: list[np.ndarray], y: np.ndarray) -> float:
    logits = predict_logits(model, arrays)
    loss = nn.BCEWithLogitsLoss()
    return float(loss(torch.from_numpy(logits.astype(np.float32)), torch.from_numpy(y.astype(np.float32))).item())


def fit_torch_model(
    model: nn.Module,
    train_arrays: list[np.ndarray],
    y_train: np.ndarray,
    val_arrays: list[np.ndarray],
    y_val: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
) -> tuple[nn.Module, list[float]]:
    torch.manual_seed(seed)
    y_train = np.asarray(y_train, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    n = len(y_train)
    rng = np.random.default_rng(seed)
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    wait = 0
    train_losses: list[float] = []
    for _epoch in range(int(epochs)):
        model.train()
        order = rng.permutation(n)
        losses = []
        for start in range(0, n, int(batch_size)):
            idx = order[start : start + int(batch_size)]
            batch = [torch.from_numpy(np.ascontiguousarray(a[idx], dtype=np.float32)) for a in train_arrays]
            target = torch.from_numpy(y_train[idx])
            opt.zero_grad()
            loss = criterion(model(*batch), target)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        train_losses.append(float(np.mean(losses)))
        val_loss = _bce(model, val_arrays, y_val)
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= int(patience):
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, train_losses


def mc_dropout_probabilities(
    model: nn.Module,
    arrays: list[np.ndarray],
    *,
    passes: int,
    temperature: float,
) -> np.ndarray:
    """Mean sigmoid(logit / T) over dropout passes. Modality dropout stays off."""
    dropout_p = getattr(model, "modality_dropout_p", 0.0)
    if hasattr(model, "modality_dropout_p"):
        model.modality_dropout_p = 0.0
    model.train()
    tensors = _as_tensors(arrays)
    samples = []
    with torch.no_grad():
        for _ in range(int(passes)):
            logits = model(*tensors).detach().cpu().numpy()
            samples.append(sigmoid(logits / temperature))
    model.eval()
    if hasattr(model, "modality_dropout_p"):
        model.modality_dropout_p = dropout_p
    return np.mean(samples, axis=0)

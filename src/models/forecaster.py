"""Mask-aware multimodal HWC risk forecaster."""

from __future__ import annotations

import torch
from torch import nn

from .encoders import TabularEncoder
from .fusion import ConcatFusion


class HWCRiskForecaster(nn.Module):
    """Encode each modality, gate it by a per-sample mask, and predict a logit.

    During training, each sample drops each modality with probability
    `modality_dropout_p`, keeping at least one originally available modality.
    """

    def __init__(
        self,
        wildlife_dim: int = 32,
        environment_dim: int = 16,
        spatial_dim: int = 16,
        historical_dim: int = 16,
        emb_dim: int = 32,
        fusion_hidden: int = 64,
        dropout: float = 0.2,
        modality_dropout_p: float = 0.0,
        input_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        dims = (
            list(input_dims)
            if input_dims is not None
            else [wildlife_dim, environment_dim, spatial_dim, historical_dim]
        )
        self.input_dims = dims
        self.modality_dropout_p = modality_dropout_p
        self.encoders = nn.ModuleList(
            [TabularEncoder(dim, emb_dim, dropout) for dim in dims]
        )
        self.fusion = ConcatFusion(emb_dim * len(dims) + len(dims), fusion_hidden, dropout)
        self.head = nn.Linear(fusion_hidden, 1)

    def _per_sample_dropout(self, mask: torch.Tensor) -> torch.Tensor:
        keep = (torch.rand(mask.shape, device=mask.device) >= self.modality_dropout_p).to(mask.dtype)
        out = mask * keep
        missing = out.sum(dim=1) <= 0
        if not bool(missing.any()):
            return out
        out = out.clone()
        for i in range(out.shape[1]):
            restore = missing & (mask[:, i] > 0)
            out[restore, i] = mask[restore, i]
            missing = missing & ~restore
        still = out.sum(dim=1) <= 0
        if bool(still.any()):
            out[still, 0] = 1
        return out

    def gated_embeddings(
        self, inputs: tuple[torch.Tensor, ...], mask: torch.Tensor
    ) -> list[torch.Tensor]:
        embeddings = []
        for i, (encoder, features) in enumerate(zip(self.encoders, inputs)):
            gate = mask[:, i : i + 1]
            embeddings.append(encoder(features * gate) * gate)
        return embeddings

    def forward(self, *inputs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if len(inputs) != len(self.encoders):
            raise ValueError(
                f"Expected {len(self.encoders)} modality tensors, got {len(inputs)}"
            )
        ref = inputs[0]
        if mask is None:
            mask = torch.ones(ref.shape[0], len(inputs), device=ref.device, dtype=ref.dtype)
        else:
            mask = mask.to(device=ref.device, dtype=ref.dtype)
        if self.training and self.modality_dropout_p > 0:
            mask = self._per_sample_dropout(mask)
        fused = self.fusion(self.gated_embeddings(inputs, mask), mask)
        return self.head(fused).squeeze(-1)

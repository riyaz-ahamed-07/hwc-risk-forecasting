"""End-to-end multimodal HWC risk forecaster."""

from __future__ import annotations

import torch
from torch import nn

from .encoders import TabularEncoder
from .fusion import ConcatFusion


class HWCRiskForecaster(nn.Module):
    """
    Encodes four tabular modality blocks, fuses them, and predicts conflict risk.

    Optional modality dropout during training simulates missing sensors/cameras.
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
    ) -> None:
        super().__init__()
        self.modality_dropout_p = modality_dropout_p
        self.wildlife_enc = TabularEncoder(wildlife_dim, emb_dim, dropout)
        self.env_enc = TabularEncoder(environment_dim, emb_dim, dropout)
        self.spatial_enc = TabularEncoder(spatial_dim, emb_dim, dropout)
        self.hist_enc = TabularEncoder(historical_dim, emb_dim, dropout)
        self.fusion = ConcatFusion(emb_dim * 4, fusion_hidden, dropout)
        self.head = nn.Linear(fusion_hidden, 1)

    def _drop_modalities(
        self, embeddings: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        if not self.training or self.modality_dropout_p <= 0:
            return embeddings
        kept = []
        for e in embeddings:
            if torch.rand(1).item() < self.modality_dropout_p:
                kept.append(torch.zeros_like(e))
            else:
                kept.append(e)
        # Keep at least one modality active
        if all((k.abs().sum() == 0).item() for k in kept):
            kept[0] = embeddings[0]
        return kept

    def forward(
        self,
        wildlife: torch.Tensor,
        environment: torch.Tensor,
        spatial: torch.Tensor,
        historical: torch.Tensor,
    ) -> torch.Tensor:
        emb = [
            self.wildlife_enc(wildlife),
            self.env_enc(environment),
            self.spatial_enc(spatial),
            self.hist_enc(historical),
        ]
        emb = self._drop_modalities(emb)
        fused = self.fusion(emb)
        logits = self.head(fused).squeeze(-1)
        return logits

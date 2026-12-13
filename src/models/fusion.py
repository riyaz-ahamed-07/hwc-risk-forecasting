"""Feature fusion strategies."""

from __future__ import annotations

import torch
from torch import nn


class ConcatFusion(nn.Module):
    """Concatenate modality embeddings and the modality mask, then project.

    The mask lets the head tell a missing modality from a real zero embedding.
    """

    def __init__(self, in_dim: int, hidden: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

    def forward(self, embeddings: list[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat(embeddings + [mask], dim=-1)
        return self.proj(x)

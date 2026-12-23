"""HALO-Net v2: a zero-start residual on top of a fitted baseline logit."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class HaloNetV2(nn.Module):
    """Wider MLP residual plus an optional self-exciting history term.

    The last linear layer and the self-exciting scale start at zero, so the
    first forward pass returns the anchor logit unchanged.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        dropout: float = 0.1,
        use_stpp: bool = True,
    ) -> None:
        super().__init__()
        self.use_stpp = use_stpp
        self.backbone = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.residual = nn.Linear(d_model, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.w_own = nn.Parameter(torch.tensor(0.0))
        self.w_nbr = nn.Parameter(torch.tensor(0.0))
        self.stpp_scale = nn.Parameter(torch.tensor(0.0))

    def residual_logit(
        self,
        features: torch.Tensor,
        hist_own: torch.Tensor,
        hist_nbr: torch.Tensor,
    ) -> torch.Tensor:
        delta = self.residual(self.backbone(features)).squeeze(-1)
        if self.use_stpp:
            hawkes = F.softplus(self.w_own) * hist_own + F.softplus(self.w_nbr) * hist_nbr
            delta = delta + self.stpp_scale * hawkes
        return delta

    def forward(
        self,
        features: torch.Tensor,
        anchor_logit: torch.Tensor,
        hist_own: torch.Tensor,
        hist_nbr: torch.Tensor,
    ) -> torch.Tensor:
        return anchor_logit + self.residual_logit(features, hist_own, hist_nbr)

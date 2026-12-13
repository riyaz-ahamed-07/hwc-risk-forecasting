"""Small HALO-Net: Perceiver fusion, optional graph mix, STPP intensity, reporting head."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class HaloNet(nn.Module):
    def __init__(
        self,
        modality_dims: list[int],
        report_dim: int,
        d_model: int = 32,
        n_latents: int = 4,
        n_experts: int = 2,
        n_regions: int = 1,
        use_stpp: bool = True,
        use_reporting: bool = True,
        use_mmoe: bool = True,
        use_moddrop: bool = True,
        use_graph: bool = True,
        use_dann: bool = True,
        use_aux: bool = True,
        moddrop_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.use_stpp = use_stpp
        self.use_reporting = use_reporting
        self.use_mmoe = use_mmoe
        self.use_moddrop = use_moddrop
        self.use_graph = use_graph
        self.use_dann = use_dann
        self.use_aux = use_aux
        self.moddrop_p = moddrop_p
        self.encoders = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, d_model), nn.ReLU(), nn.Linear(d_model, d_model)) for d in modality_dims]
        )
        self.absent = nn.ParameterList([nn.Parameter(torch.randn(d_model) * 0.02) for _ in modality_dims])
        self.latents = nn.Parameter(torch.randn(n_latents, d_model) * 0.02)
        self.graph_proj = nn.Linear(d_model, d_model)
        experts = []
        for _ in range(n_experts if use_mmoe else 1):
            experts.append(nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)))
        self.experts = nn.ModuleList(experts)
        self.gate = nn.Linear(d_model, len(self.experts))
        self.risk = nn.Linear(d_model, 1)
        self.w_own = nn.Parameter(torch.tensor(0.1))
        self.w_nbr = nn.Parameter(torch.tensor(0.1))
        self.report = nn.Sequential(nn.Linear(report_dim, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.aux = nn.Linear(d_model, 1)
        self.domain = nn.Linear(d_model, max(n_regions, 2))

    def _drop_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if not (self.training and self.use_moddrop and self.moddrop_p > 0):
            return mask
        keep = (torch.rand(mask.shape, device=mask.device) >= self.moddrop_p).to(mask.dtype)
        out = mask * keep
        missing = out.sum(dim=1) <= 0
        if bool(missing.any()):
            out = out.clone()
            out[missing, 0] = 1
        return out

    def encode(self, modalities: list[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        mask = self._drop_mask(mask)
        tokens = []
        for i, (encoder, features) in enumerate(zip(self.encoders, modalities)):
            gate = mask[:, i : i + 1]
            tokens.append(encoder(features) * gate + self.absent[i].view(1, -1) * (1.0 - gate))
        tok = torch.stack(tokens, dim=1)
        query = self.latents.unsqueeze(0).expand(tok.shape[0], -1, -1)
        scores = torch.matmul(query, tok.transpose(1, 2)) / (tok.shape[-1] ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(weights, tok).mean(dim=1)
        return mixed

    def _mix(self, latent: torch.Tensor, cells: list[str], neighbors: dict[str, list[str]]) -> torch.Tensor:
        if not self.use_graph:
            return latent
        acc = torch.zeros_like(latent)
        count = torch.zeros(latent.shape[0], 1, device=latent.device)
        index = {cell: i for i, cell in enumerate(cells)}
        for i, cell in enumerate(cells):
            for nb in neighbors.get(cell, []):
                j = index.get(nb)
                if j is None:
                    continue
                acc[i] = acc[i] + latent[j]
                count[i] = count[i] + 1
        count = count.clamp(min=1.0)
        return latent + self.graph_proj(acc / count)

    def heads(
        self,
        latent: torch.Tensor,
        hist_own: torch.Tensor,
        hist_nbr: torch.Tensor,
        report_x: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.use_mmoe and len(self.experts) > 1:
            stacked = torch.stack([expert(latent) for expert in self.experts], dim=1)
            gate = torch.softmax(self.gate(latent), dim=-1).unsqueeze(-1)
            hidden = (stacked * gate).sum(dim=1)
        else:
            hidden = self.experts[0](latent)
        base = self.risk(hidden).squeeze(-1)
        if self.use_stpp:
            lam = (
                F.softplus(base)
                + F.softplus(self.w_own) * hist_own.squeeze(-1)
                + F.softplus(self.w_nbr) * hist_nbr.squeeze(-1)
            )
            psi = 1.0 - torch.exp(-lam.clamp(max=20.0))
        else:
            psi = torch.sigmoid(base)
        if self.use_reporting:
            rho = torch.sigmoid(self.report(report_x).squeeze(-1))
        else:
            rho = torch.ones_like(psi)
        p_obs = (psi * rho).clamp(1e-6, 1.0 - 1e-6)
        aux = self.aux(latent).squeeze(-1) if self.use_aux else torch.zeros_like(psi)
        domain_logits = self.domain(grad_reverse(latent)) if self.use_dann else latent.new_zeros(latent.shape[0], 2)
        return {"psi": psi, "rho": rho, "p_obs": p_obs, "aux": aux, "domain_logits": domain_logits, "latent": latent}

    def forward_week(
        self,
        modalities: list[torch.Tensor],
        mask: torch.Tensor,
        hist_own: torch.Tensor,
        hist_nbr: torch.Tensor,
        report_x: torch.Tensor,
        cells: list[str],
        neighbors: dict[str, list[str]],
    ) -> dict[str, torch.Tensor]:
        latent = self._mix(self.encode(modalities, mask), cells, neighbors)
        return self.heads(latent, hist_own, hist_nbr, report_x)

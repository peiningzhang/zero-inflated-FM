"""Shared conditional mean head for mild RMSE calibration (hybrid dual-tail)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mlp import MLP


class ConditionalMeanHead(nn.Module):
    """Predicts log1p(E[Y|X]) on positive support for mean anchoring."""

    def __init__(self, h_dim: int, hidden: int = 64):
        super().__init__()
        self.mlp = MLP(h_dim, hidden, 1, layers=3)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h)

    def predict_y(self, h: torch.Tensor) -> torch.Tensor:
        return torch.expm1(self.forward(h)).clamp(min=0)

    def loss(self, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pos = y.squeeze(-1) > 0
        if pos.sum() == 0:
            return torch.tensor(0.0, device=h.device, requires_grad=True)
        target = torch.log1p(y[pos])
        pred = self.forward(h[pos])
        return F.mse_loss(pred, target)


def hybrid_blend_y(
    y_cfm: torch.Tensor,
    mu_y: torch.Tensor,
    b: torch.Tensor,
    tail_bin: int,
    mean_blend_common: float,
    mean_blend_tail: float,
    tail_shape_scale: float = 1.0,
) -> torch.Tensor:
    """
    Common buckets: mild log-space blend toward conditional mean (RMSE stability).
    Tail bucket: mean anchor + scaled log-residual (shape/tail only).
    """
    y_cfm = y_cfm.clamp(min=0)
    mu_y = mu_y.clamp(min=0)
    log_cfm = torch.log1p(y_cfm)
    log_mu = torch.log1p(mu_y)

    b_flat = b.long().view(-1)
    tail_mask = b_flat == tail_bin
    log_out = log_cfm.clone()

    if (~tail_mask).any() and mean_blend_common > 0:
        idx = ~tail_mask
        a = mean_blend_common
        log_out[idx] = (1.0 - a) * log_cfm[idx] + a * log_mu[idx]

    if tail_mask.any() and tail_shape_scale > 0:
        idx = tail_mask
        log_out[idx] = log_mu[idx] + tail_shape_scale * (log_cfm[idx] - log_mu[idx])

    if tail_mask.any() and mean_blend_tail > 0 and mean_blend_tail != mean_blend_common:
        idx = tail_mask
        a = mean_blend_tail
        log_tail = log_out[idx]
        log_out[idx] = (1.0 - a) * log_tail + a * log_mu[idx]

    return torch.expm1(log_out).clamp(min=0)

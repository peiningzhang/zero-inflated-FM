"""ZIFM-style positive flow matching for ZI-TabCascade high-res (diagnostic transplant)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from src.models.mlp import VelocityMLP
from src.zi_tabcascade.lowres_mlp import LowResMLP, ZeroAuxHead
from src.zi_tabcascade.mean_cal import ConditionalMeanHead, hybrid_blend_y
from src.zifm.flow import _inv_log_positive, cfm_loss, integrate_velocity

ConditionMode = Literal["x_only", "x_plus_bucket"]


class ZifmPositiveFM(nn.Module):
    """High-res generator using the same CFM path as ZIFM (VelocityMLP + log1p/tail_scale)."""

    def __init__(
        self,
        x_dim: int,
        hidden: int = 256,
        log_positive: bool = True,
        tail_scale: float = 2.0,
        condition_mode: ConditionMode = "x_only",
        n_bins: int = 0,
        bin_emb_dim: int = 8,
    ):
        super().__init__()
        self.log_positive = log_positive
        self.tail_scale = float(tail_scale)
        self.condition_mode = condition_mode
        self.n_bins = n_bins
        self.bin_emb = (
            nn.Embedding(n_bins + 1, bin_emb_dim) if condition_mode == "x_plus_bucket" else None
        )
        vel_x_dim = x_dim + (bin_emb_dim if self.bin_emb is not None else 0)
        self.velocity = VelocityMLP(vel_x_dim, hidden=hidden)

    def _cond_x(self, x: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        if self.bin_emb is None or b is None:
            return x
        return torch.cat([x, self.bin_emb(b.long())], dim=-1)

    def loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return cfm_loss(
            self.velocity,
            self._cond_x(x, b),
            y,
            positive_only=True,
            log_positive=self.log_positive,
            tail_scale=self.tail_scale,
        )

    @torch.no_grad()
    def sample_z(
        self,
        x: torch.Tensor,
        b: torch.Tensor | None = None,
        steps: int = 50,
        tail_cal: TailCalibration | None = None,
    ) -> torch.Tensor:
        xc = self._cond_x(x, b)
        y_init = torch.randn(x.shape[0], 1, device=x.device)
        z, _ = integrate_velocity(self.velocity, xc, y_init, steps)
        return z

    @torch.no_grad()
    def sample_y(
        self,
        x: torch.Tensor,
        steps: int = 50,
        tail_cal: TailCalibration | None = None,
    ) -> torch.Tensor:
        z = self.sample_z(x, None, steps=steps, tail_cal=tail_cal)
        return self.inv_y(z, tail_cal=tail_cal)

    def inv_y(self, z: torch.Tensor, tail_cal: TailCalibration | None = None) -> torch.Tensor:
        from src.zi_tabcascade.tail_calibration import TailCalibration as _TC

        cal: _TC | None = tail_cal
        scale = cal.effective_inv_scale(self.tail_scale) if cal else self.tail_scale
        y = _inv_log_positive(z, self.log_positive, scale)
        y = y.clamp(min=0).squeeze(-1)
        if cal is not None:
            y = cal.apply_positive(y)
        return y


@torch.no_grad()
def sample_y_multi_zifm_fm(
    encoder: nn.Module,
    lowres: LowResMLP,
    highres: ZifmPositiveFM,
    x: torch.Tensor,
    k: int,
    steps: int,
    stage: str,
    zero_aux: ZeroAuxHead | None = None,
    batch_size: int = 512,
    mean_head: ConditionalMeanHead | None = None,
    tail_bin: int = 4,
    hybrid_mean: bool = False,
    mean_blend_common: float = 0.0,
    mean_blend_tail: float = 0.0,
    tail_shape_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Cascade sampling with ZIFM-style positive FM on raw X."""
    n = x.shape[0]
    chunks: list[np.ndarray] = []
    p0_chunks: list[np.ndarray] = []
    use_hybrid = mean_head is not None and hybrid_mean

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        hb = encoder(xb)
        nb = xb.shape[0]
        h_rep = hb.repeat_interleave(k, dim=0)
        x_rep = xb.repeat_interleave(k, dim=0)

        if stage == "1a" and zero_aux is not None:
            p0 = zero_aux.prob_zero(hb)
            p0_chunks.append(p0.cpu().numpy())
            p0_rep = p0.repeat_interleave(k)
            is_zero = torch.rand(nb * k, device=x.device) < p0_rep
            b_rep = lowres.sample_b(h_rep) + 1
            z = highres.sample_z(x_rep, b_rep if highres.bin_emb else None, steps=steps)
            y = highres.inv_y(z)
            y = torch.where(is_zero, torch.zeros_like(y), y)
            y_mat = y.view(nb, k)
        else:
            b_rep = lowres.sample_b(h_rep)
            if stage == "1a":
                b_rep = b_rep + 1
            z = highres.sample_z(x_rep, b_rep if highres.bin_emb else None, steps=steps)
            y = highres.inv_y(z)
            if use_hybrid and mean_head is not None:
                mu = mean_head.predict_y(h_rep).squeeze(-1)
                y = hybrid_blend_y(
                    y,
                    mu,
                    b_rep,
                    tail_bin,
                    mean_blend_common,
                    mean_blend_tail,
                    tail_shape_scale,
                )
            if stage in ("1b", "2"):
                y = torch.where(b_rep == 0, torch.zeros_like(y), y)
            y_mat = y.view(nb, k)

        chunks.append(y_mat.cpu().numpy())

    samples = np.concatenate(chunks, axis=0)
    p0_np = np.concatenate(p0_chunks) if p0_chunks else None
    return samples, p0_np

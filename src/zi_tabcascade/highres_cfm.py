"""High-resolution CFM generator p(Z | X, B) on log1p(Y)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mlp import MLP
from src.zi_tabcascade.lowres_mlp import LowResMLP, ZeroAuxHead
from src.zi_tabcascade.mean_cal import ConditionalMeanHead, hybrid_blend_y


@dataclass
class TailConfig:
    tail_scale: float = 1.0
    tail_weight_power: float = 0.0
    bucket_loss_weights: list[float] | None = None
    dual_tail_head: bool = False
    tail_bin: int = 4
    hybrid_mean: bool = False
    mean_blend_common: float = 0.0
    mean_blend_tail: float = 0.0
    tail_shape_scale: float = 1.0


class HighResCFM(nn.Module):
    def __init__(
        self,
        h_dim: int,
        n_bins: int,
        hidden: int = 128,
        bin_emb_dim: int = 8,
        dual_tail_head: bool = False,
        tail_bin: int = 4,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.bin_emb = nn.Embedding(n_bins + 1, bin_emb_dim)
        self.cond_dim = h_dim + bin_emb_dim
        self.dual_tail_head = dual_tail_head
        self.tail_bin = tail_bin
        self.velocity = MLP(self.cond_dim + 2, hidden, 1, layers=4)
        if dual_tail_head:
            self.velocity_tail = MLP(self.cond_dim + 2, hidden, 1, layers=4)
        self.tail = TailConfig(dual_tail_head=dual_tail_head, tail_bin=tail_bin)

    def set_tail_config(self, cfg: TailConfig) -> None:
        self.tail = cfg
        self.dual_tail_head = cfg.dual_tail_head
        self.tail_bin = cfg.tail_bin
        if cfg.dual_tail_head and not hasattr(self, "velocity_tail"):
            hidden = self.velocity.net[0].out_features
            self.velocity_tail = MLP(self.cond_dim + 2, hidden, 1, layers=4)

    def _cond(self, h: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([h, self.bin_emb(b.long())], dim=-1)

    def _vel(self, net: nn.Module, t: torch.Tensor, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.expand(z.shape[0])
        t = t.view(-1, 1)
        inp = torch.cat([cond, z, t], dim=-1)
        return net(inp)

    def forward(self, t: torch.Tensor, z: torch.Tensor, h: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        cond = self._cond(h, b)
        if not self.dual_tail_head:
            return self._vel(self.velocity, t, z, cond)
        out = torch.zeros_like(z)
        b_flat = b.long().view(-1)
        tail_mask = b_flat == self.tail_bin
        if (~tail_mask).any():
            idx = ~tail_mask
            t_sub = t[idx] if t.numel() == z.shape[0] else t
            out[idx] = self._vel(self.velocity, t_sub, z[idx], cond[idx])
        if tail_mask.any():
            idx = tail_mask
            t_sub = t[idx] if t.numel() == z.shape[0] else t
            out[idx] = self._vel(self.velocity_tail, t_sub, z[idx], cond[idx])
        return out

    def _transform_z(self, y: torch.Tensor) -> torch.Tensor:
        scale = self.tail.tail_scale
        if scale != 1.0:
            return torch.log1p(y / scale)
        return torch.log1p(y)

    def _sample_weights(self, y: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        yv = y.squeeze(-1)
        w = torch.ones_like(yv)
        if self.tail.tail_weight_power > 0:
            n = max(len(yv), 1)
            rank = yv.argsort().argsort().float() / max(n - 1, 1)
            w = w * (rank + 1e-3) ** self.tail.tail_weight_power
        if self.tail.bucket_loss_weights is not None:
            bw = torch.as_tensor(self.tail.bucket_loss_weights, device=y.device, dtype=y.dtype)
            idx = b.long().squeeze(-1)
            if idx.max() >= len(bw):
                idx = (idx - 1).clamp(min=0, max=len(bw) - 1)
            else:
                idx = idx.clamp(max=len(bw) - 1)
            w = w * bw[idx]
        return w.view(-1, 1)

    def loss(self, h: torch.Tensor, b: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mask = y.squeeze(-1) > 0
        if mask.sum() == 0:
            return torch.tensor(0.0, device=h.device, requires_grad=True)
        h, b, y = h[mask], b[mask], y[mask]
        z = self._transform_z(y)
        z0 = torch.randn_like(z)
        t = torch.rand(z.shape[0], device=z.device)
        t_view = t.view(-1, 1)
        z_t = t_view * z + (1.0 - t_view) * z0
        target_v = z - z0
        pred_v = self.forward(t, z_t, h, b)
        w = self._sample_weights(y, b)
        return (w * (pred_v - target_v) ** 2).mean()

    @torch.no_grad()
    def sample_z(self, h: torch.Tensor, b: torch.Tensor, steps: int = 50) -> torch.Tensor:
        z = torch.randn(h.shape[0], 1, device=h.device)
        dt = 1.0 / steps
        t = torch.zeros(h.shape[0], device=h.device)
        for _ in range(steps):
            v = self.forward(t, z, h, b)
            z = z + dt * v
            t = t + dt
        return z


@torch.no_grad()
def sample_y_multi(
    encoder: nn.Module,
    lowres: LowResMLP,
    highres: HighResCFM,
    x: torch.Tensor,
    k: int,
    steps: int,
    stage: str,
    zero_aux: ZeroAuxHead | None = None,
    batch_size: int = 512,
    mean_head: ConditionalMeanHead | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    n = x.shape[0]
    chunks: list[np.ndarray] = []
    p0_chunks: list[np.ndarray] = []
    tail_scale = highres.tail.tail_scale

    tail_cfg = highres.tail
    use_hybrid = mean_head is not None and tail_cfg.hybrid_mean

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        hb = encoder(xb)
        nb = xb.shape[0]
        h_rep = hb.repeat_interleave(k, dim=0)

        if stage == "1a" and zero_aux is not None:
            p0 = zero_aux.prob_zero(hb)
            p0_chunks.append(p0.cpu().numpy())
            p0_rep = p0.repeat_interleave(k)
            is_zero = torch.rand(nb * k, device=x.device) < p0_rep
            b_rep = lowres.sample_b(h_rep) + 1
            z = highres.sample_z(h_rep, b_rep, steps=steps)
            y = torch.expm1(z).clamp(min=0).squeeze(-1)
            if tail_scale != 1.0:
                y = y * tail_scale
            y = torch.where(is_zero, torch.zeros_like(y), y)
            y_mat = y.view(nb, k)
        else:
            b_rep = lowres.sample_b(h_rep)
            if stage == "1a":
                b_rep = b_rep + 1
            z = highres.sample_z(h_rep, b_rep, steps=steps)
            y = torch.expm1(z).clamp(min=0).squeeze(-1)
            if tail_scale != 1.0:
                y = y * tail_scale
            if use_hybrid:
                mu = mean_head.predict_y(h_rep).squeeze(-1)
                y = hybrid_blend_y(
                    y,
                    mu,
                    b_rep,
                    highres.tail_bin,
                    tail_cfg.mean_blend_common,
                    tail_cfg.mean_blend_tail,
                    tail_cfg.tail_shape_scale,
                )
            if stage in ("1b", "2"):
                y = torch.where(b_rep == 0, torch.zeros_like(y), y)
            y_mat = y.view(nb, k)

        chunks.append(y_mat.cpu().numpy())

    samples = np.concatenate(chunks, axis=0)
    p0_np = np.concatenate(p0_chunks) if p0_chunks else None
    return samples, p0_np


class DeltaHighResCFM(nn.Module):
    """CFM on residual delta = log1p(y_true) - log1p(y_base)."""

    def __init__(
        self,
        h_dim: int,
        n_bins: int,
        hidden: int = 128,
        bin_emb_dim: int = 8,
        z_base_dim: int = 16,
        delta_max: float = 2.0,
    ):
        super().__init__()
        self.bin_emb = nn.Embedding(n_bins + 1, bin_emb_dim)
        self.z_base_proj = nn.Linear(1, z_base_dim)
        self.cond_dim = h_dim + bin_emb_dim + z_base_dim
        self.velocity = MLP(self.cond_dim + 2, hidden, 1, layers=4)
        self.delta_max = float(delta_max)

    def _cond(self, h: torch.Tensor, b: torch.Tensor, z_base: torch.Tensor) -> torch.Tensor:
        return torch.cat([h, self.bin_emb(b.long()), self.z_base_proj(z_base)], dim=-1)

    def forward(
        self,
        t: torch.Tensor,
        delta_t: torch.Tensor,
        h: torch.Tensor,
        b: torch.Tensor,
        z_base: torch.Tensor,
    ) -> torch.Tensor:
        if t.dim() == 0:
            t = t.expand(delta_t.shape[0])
        t = t.view(-1, 1)
        cond = self._cond(h, b, z_base)
        inp = torch.cat([cond, delta_t, t], dim=-1)
        return self.velocity(inp)

    def _target_delta(self, y_true: torch.Tensor, y_base: torch.Tensor) -> torch.Tensor:
        delta = torch.log1p(y_true.clamp(min=0)) - torch.log1p(y_base.clamp(min=0))
        return delta.clamp(min=-self.delta_max, max=self.delta_max)

    def loss(
        self,
        h: torch.Tensor,
        b: torch.Tensor,
        y_true: torch.Tensor,
        y_base: torch.Tensor,
    ) -> torch.Tensor:
        mask = y_true.squeeze(-1) > 0
        if mask.sum() == 0:
            return torch.tensor(0.0, device=h.device, requires_grad=True)
        h, b = h[mask], b[mask]
        y_true, y_base = y_true[mask], y_base[mask]
        z_base = torch.log1p(y_base.clamp(min=0))
        delta = self._target_delta(y_true, y_base)
        delta0 = torch.randn_like(delta)
        t = torch.rand(delta.shape[0], device=delta.device)
        tv = t.view(-1, 1)
        delta_t = tv * delta + (1.0 - tv) * delta0
        target_v = delta - delta0
        pred_v = self.forward(t, delta_t, h, b, z_base)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample_delta(
        self,
        h: torch.Tensor,
        b: torch.Tensor,
        y_base: torch.Tensor,
        steps: int = 50,
    ) -> torch.Tensor:
        z_base = torch.log1p(y_base.clamp(min=0))
        delta = torch.randn(h.shape[0], 1, device=h.device)
        dt = 1.0 / steps
        t = torch.zeros(h.shape[0], device=h.device)
        for _ in range(steps):
            v = self.forward(t, delta, h, b, z_base)
            delta = delta + dt * v
            t = t + dt
        return delta.clamp(min=-self.delta_max, max=self.delta_max)


@torch.no_grad()
def apply_residual_blend(
    y_cfm: np.ndarray,
    y_zifm: np.ndarray,
    b: np.ndarray,
    alpha_by_bucket: list[float],
) -> np.ndarray:
    """Blend CFM samples toward ZIFM base in log-space by bucket."""
    log_c = np.log1p(np.clip(y_cfm, 0, None))
    log_z = np.log1p(np.clip(y_zifm, 0, None))
    b_idx = np.asarray(b, dtype=np.int64)
    if b_idx.shape != y_cfm.shape:
        raise ValueError(f"Bucket shape {b_idx.shape} must match sample shape {y_cfm.shape}")
    alpha_arr = np.zeros_like(y_cfm, dtype=np.float64)
    max_idx = len(alpha_by_bucket) - 1
    safe_idx = np.clip(b_idx, 0, max(0, max_idx))
    if len(alpha_by_bucket) > 0:
        alpha_arr = np.take(np.asarray(alpha_by_bucket, dtype=np.float64), safe_idx)
    out = np.expm1(log_c + alpha_arr * (log_z - log_c))
    return np.clip(out, 0, None)

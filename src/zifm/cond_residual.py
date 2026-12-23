"""Conditional residual ZIFM: FM on r=(log1p(y/c)-mu(x))/sigma(x), Bernoulli gate unchanged."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mlp import MLP, VelocityMLP, ZeroGateMLP
from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.flow import cfm_loss, gate_loss, gate_prob_zero, integrate_velocity
from src.zifm.gate_calibration import GateCalibration


@dataclass
class CondResidualMeta:
    tail_scale: float = 2.0
    moment_epochs: int = 20
    inference_r_tail_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CondLogMomentHead(nn.Module):
    """mu(x), sigma(x) for log1p(y / c) on positive support."""

    def __init__(self, x_dim: int, hidden: int = 256):
        super().__init__()
        self.mu_net = MLP(x_dim, hidden, 1, layers=3)
        self.log_sigma_net = MLP(x_dim, hidden, 1, layers=3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.mu_net(x)
        sigma = F.softplus(self.log_sigma_net(x)) + 1e-3
        return mu, sigma

    def moment_loss(self, x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
        pos = y.squeeze(-1) > 0
        if pos.sum() == 0:
            return torch.tensor(0.0, device=x.device, requires_grad=True)
        xp, yp = x[pos], y[pos]
        target = torch.log1p(yp / scale)
        mu, sigma = self.forward(xp)
        return F.mse_loss(mu, target) + F.mse_loss(sigma, target.std() * torch.ones_like(sigma))


def y_to_residual(
    y: torch.Tensor, x: torch.Tensor, head: CondLogMomentHead, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logy = torch.log1p(y.clamp(min=0) / scale)
    mu, sigma = head(x)
    r = (logy - mu) / sigma
    return r, mu, sigma


def residual_to_y(
    r: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    scale: float,
    r_tail_scale: float = 1.0,
) -> torch.Tensor:
    r_eff = r * float(r_tail_scale) if r_tail_scale != 1.0 else r
    logy = mu + sigma * r_eff
    return torch.expm1(logy) * scale


def cfm_loss_tail_weighted(
    velocity: VelocityMLP,
    x: torch.Tensor,
    r: torch.Tensor,
    *,
    tail_quantile: float = 0.9,
    tail_weight: float = 2.0,
) -> torch.Tensor:
    """CFM on residual r with higher weight on upper quantile of r (tail in z-space)."""
    y0 = torch.randn_like(r)
    t = torch.rand(r.shape[0], device=r.device)
    t_view = t.view(-1, 1)
    y_t = t_view * r + (1.0 - t_view) * y0
    target_v = r - y0
    pred_v = velocity(t, y_t, x)
    per = (pred_v - target_v).pow(2).mean(dim=-1)
    rq = torch.quantile(r.detach().squeeze(-1), tail_quantile)
    w = torch.ones_like(per) + float(tail_weight) * (r.squeeze(-1) >= rq).float()
    return (per * w).sum() / w.sum().clamp(min=1.0)


def train_moment_head(
    head: CondLogMomentHead,
    loader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    scale: float,
) -> float:
    head.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = head.moment_loss(xb, yb, scale)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * xb.shape[0]
        n += xb.shape[0]
    return total / max(n, 1)


def train_epoch_cond_residual(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    moment: CondLogMomentHead,
    loader,
    opt_g: torch.optim.Optimizer,
    opt_v: torch.optim.Optimizer,
    device: torch.device,
    scale: float,
    lambda_gate: float = 1.0,
    lambda_cfm: float = 1.0,
) -> dict[str, float]:
    gate.train()
    velocity.train()
    moment.eval()
    total_g, total_v, n = 0.0, 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        lg = gate_loss(gate, xb, yb) * lambda_gate
        pos = yb.squeeze(-1) > 0
        if pos.sum() == 0:
            lv = torch.tensor(0.0, device=device, requires_grad=True)
        else:
            r, _, _ = y_to_residual(yb[pos], xb[pos], moment, scale)
            lv = cfm_loss(
                velocity, xb[pos], r,
                positive_only=False,
                log_positive=False,
            ) * lambda_cfm
        opt_g.zero_grad()
        lg.backward()
        opt_g.step()
        opt_v.zero_grad()
        lv.backward()
        opt_v.step()
        bs = xb.shape[0]
        total_g += lg.item() * bs
        total_v += lv.item() * bs
        n += bs
    return {"gate_loss": total_g / n, "cfm_loss": total_v / n}


def train_epoch_cond_residual_tail_ft(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    moment: CondLogMomentHead,
    loader,
    opt_v: torch.optim.Optimizer,
    device: torch.device,
    scale: float,
    tail_quantile: float = 0.9,
    tail_weight: float = 2.0,
) -> dict[str, float]:
    gate.eval()
    for p in gate.parameters():
        p.requires_grad_(False)
    velocity.train()
    moment.eval()
    total_v, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        pos = yb.squeeze(-1) > 0
        if pos.sum() == 0:
            continue
        r, _, _ = y_to_residual(yb[pos], xb[pos], moment, scale)
        lv = cfm_loss_tail_weighted(
            velocity, xb[pos], r,
            tail_quantile=tail_quantile,
            tail_weight=tail_weight,
        )
        opt_v.zero_grad()
        lv.backward()
        opt_v.step()
        total_v += lv.item() * pos.sum().item()
        n += int(pos.sum().item())
    return {"cfm_loss": total_v / max(n, 1), "tail_weight": tail_weight}


@torch.no_grad()
def calibrate_inference_r_tail_scale(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    moment: CondLogMomentHead,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    scale: float,
    calibration: GateCalibration | None,
    scales: list[float] | None = None,
    k: int = 50,
    steps: int = 50,
) -> tuple[float, list[dict]]:
    scales = scales or [0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    x_t = torch.from_numpy(x_val).to(device)
    y_val = y_val.reshape(-1)
    rows = []
    best_s, best_score = 1.0, float("inf")
    for s in scales:
        n = x_t.shape[0]
        chunks = []
        for start in range(0, n, 512):
            end = min(start + 512, n)
            xb = x_t[start:end]
            p0 = gate_prob_zero(gate, xb, calibration)
            x_rep = xb.repeat_interleave(k, dim=0)
            p0_rep = p0.repeat_interleave(k)
            y, _, _ = sample_cond_residual(
                gate, velocity, moment, x_rep, steps, scale, calibration,
                p0_override=p0_rep, r_tail_scale=s,
            )
            chunks.append(y.view(xb.shape[0], k).cpu().numpy())
        samples = np.concatenate(chunks, 0)
        m = compute_multisample_metrics(y_val, samples)
        tail = float(m.get("positive_tail_quantile_error", 1e9))
        rmse = float(m["mean_rmse"])
        score = tail + 0.01 * rmse
        row = {
            "inference_r_tail_scale": s,
            "mean_rmse": rmse,
            "positive_tail_quantile_error": tail,
            "zero_mass_error_pooled": m.get("zero_mass_error_pooled"),
        }
        rows.append(row)
        if m["zero_mass_error_pooled"] <= 0.02 and score < best_score:
            best_score, best_s = score, s
    return best_s, rows


@torch.no_grad()
def sample_cond_residual_multi(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    moment: CondLogMomentHead,
    x: torch.Tensor,
    k: int,
    steps: int,
    scale: float,
    calibration: GateCalibration | None = None,
    r_tail_scale: float = 1.0,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[0]
    p0 = gate_prob_zero(gate, x, calibration).cpu().numpy()
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        p0_b = torch.from_numpy(p0[start:end]).to(x.device, dtype=xb.dtype)
        x_rep = xb.repeat_interleave(k, dim=0)
        p0_rep = p0_b.repeat_interleave(k)
        y, _, _ = sample_cond_residual(
            gate, velocity, moment, x_rep, steps, scale, calibration,
            p0_override=p0_rep, r_tail_scale=r_tail_scale,
        )
        chunks.append(y.view(xb.shape[0], k).cpu().numpy())
    return np.concatenate(chunks, 0), p0


@torch.no_grad()
def sample_cond_residual(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    moment: CondLogMomentHead,
    x: torch.Tensor,
    steps: int,
    scale: float,
    calibration: GateCalibration | None = None,
    p0_override: torch.Tensor | None = None,
    r_tail_scale: float = 1.0,
) -> tuple[torch.Tensor, float, int]:
    t0 = time.perf_counter()
    p0 = p0_override if p0_override is not None else gate_prob_zero(gate, x, calibration)
    bern = torch.rand_like(p0) < p0
    mu, sigma = moment(x)
    y_noise = torch.randn(x.shape[0], 1, device=x.device)
    r, _ = integrate_velocity(velocity, x, y_noise, steps)
    y_pos = residual_to_y(r, mu, sigma, scale, r_tail_scale=r_tail_scale).clamp(min=0)
    y = torch.where(bern.unsqueeze(-1), torch.zeros_like(y_pos), y_pos)
    return y, time.perf_counter() - t0, steps


def save_cond_residual_ckpt(
    path: Path,
    gate: nn.Module,
    velocity: nn.Module,
    moment: CondLogMomentHead,
    x_dim: int,
    meta: CondResidualMeta,
) -> None:
    torch.save(
        {
            "branch": "cond_residual",
            "x_dim": x_dim,
            "gate": gate.state_dict(),
            "velocity": velocity.state_dict(),
            "moment": moment.state_dict(),
            "meta": meta.to_dict(),
        },
        path,
    )


def load_cond_residual_ckpt(
    path: Path, device: torch.device, hidden: int = 256
) -> tuple[ZeroGateMLP, VelocityMLP, CondLogMomentHead, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    x_dim = int(ckpt["x_dim"])
    gate = ZeroGateMLP(x_dim, hidden).to(device)
    velocity = VelocityMLP(x_dim, hidden).to(device)
    moment = CondLogMomentHead(x_dim, hidden).to(device)
    gate.load_state_dict(ckpt["gate"])
    velocity.load_state_dict(ckpt["velocity"])
    moment.load_state_dict(ckpt["moment"])
    return gate, velocity, moment, ckpt.get("meta", {})

"""Distributional fine-tuning: frozen gate, CFM + energy + tail-quantile penalties."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.flow import cfm_loss, gate_prob_zero, integrate_velocity, sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import LogPositiveTransform, load_log_transform


@dataclass
class DistFTConfig:
    lambda_energy: float = 0.05
    lambda_tail: float = 0.1
    sample_k_penalty: int = 8
    tail_quantiles: tuple[float, ...] = (0.9, 0.95, 0.99)
    w_rmse: float = 0.4
    w_pos_w: float = 0.3
    w_tail: float = 0.3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def energy_score_1d(samples: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """samples (n,k), y (n,1) — differentiable energy on positive rows only."""
    yv = y.squeeze(-1)
    pos = yv > 0
    if pos.sum() < 2:
        return torch.tensor(0.0, device=samples.device, requires_grad=True)
    s = samples[pos]
    yt = yv[pos].unsqueeze(1).expand_as(s)
    term1 = torch.abs(s - yt).mean()
    idx = torch.randperm(s.shape[0], device=s.device)[: min(256, s.shape[0])]
    sp = s[idx]
    term2 = 0.5 * torch.abs(sp.unsqueeze(1) - sp.unsqueeze(2)).mean()
    return term1 - term2


def tail_quantile_penalty(
    samples: torch.Tensor,
    y: torch.Tensor,
    levels: tuple[float, ...] = (0.9, 0.95, 0.99),
) -> torch.Tensor:
    yv = y.reshape(-1)
    pos = yv > 0
    if pos.sum() < 10:
        return torch.tensor(0.0, device=samples.device, requires_grad=True)
    s = samples[pos]
    yt = yv[pos]
    errs = []
    for alpha in levels:
        qs = torch.quantile(s, alpha)
        qt = torch.quantile(yt, alpha)
        errs.append(torch.abs(qs - qt))
    return torch.stack(errs).mean()


@torch.no_grad()
def penalty_samples(
    velocity: nn.Module,
    x: torch.Tensor,
    k: int,
    steps: int,
    log_transform: LogPositiveTransform | None,
) -> torch.Tensor:
    """K short FM draws starting from noise (positive path, no gate)."""
    n = x.shape[0]
    x_rep = x.repeat_interleave(k, dim=0)
    y0 = torch.randn(n * k, 1, device=x.device)
    y, _ = integrate_velocity(velocity, x_rep, y0, steps)
    if log_transform is not None:
        y = log_transform.inverse(y)
    return y.view(n, k).clamp(min=0)


def train_epoch_dist_ft(
    gate: nn.Module,
    velocity: nn.Module,
    loader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    log_transform: LogPositiveTransform | None,
    cfg: DistFTConfig,
    tail_scale: float = 2.0,
) -> dict[str, float]:
    gate.eval()
    for p in gate.parameters():
        p.requires_grad_(False)
    velocity.train()
    total_cfm, total_e, total_t, n = 0.0, 0.0, 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        lv = cfm_loss(
            velocity, xb, yb,
            positive_only=True,
            log_positive=log_transform is None,
            tail_scale=tail_scale,
            log_transform=log_transform,
        )
        samp = penalty_samples(
            velocity, xb, cfg.sample_k_penalty, steps=20, log_transform=log_transform
        )
        le = energy_score_1d(samp, yb)
        lt = tail_quantile_penalty(samp, yb, cfg.tail_quantiles)
        loss = lv + cfg.lambda_energy * le + cfg.lambda_tail * lt
        opt.zero_grad()
        loss.backward()
        opt.step()
        bs = xb.shape[0]
        total_cfm += lv.item() * bs
        total_e += le.item() * bs
        total_t += lt.item() * bs
        n += bs
    return {
        "cfm_loss": total_cfm / n,
        "energy_penalty": total_e / n,
        "tail_penalty": total_t / n,
    }


def val_composite_score(metrics: dict[str, float], cfg: DistFTConfig) -> float:
    rmse = float(metrics["mean_rmse"])
    pos_w = float(metrics.get("positive_wasserstein", 0.0))
    tail = float(metrics.get("positive_tail_quantile_error", 0.0))
    return cfg.w_rmse * rmse + cfg.w_pos_w * pos_w + cfg.w_tail * tail


def eval_dist_ft_val(
    gate: nn.Module,
    velocity: nn.Module,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    log_transform: LogPositiveTransform | None,
    calibration: GateCalibration | None,
    k: int = 50,
    steps: int = 50,
    tail_scale: float = 2.0,
) -> dict[str, float]:
    x_t = torch.from_numpy(x_val).to(device)
    samples, p0 = sample_zifm_multi(
        gate, velocity, x_t, k=k, steps=steps,
        log_positive=log_transform is None,
        tail_scale=tail_scale,
        log_transform=log_transform,
        calibration=calibration,
    )
    return compute_multisample_metrics(y_val.reshape(-1), samples, gate_p0=p0)

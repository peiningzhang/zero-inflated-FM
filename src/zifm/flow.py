"""Flow matching losses and sampling."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from src.models.mlp import VelocityMLP, ZeroGateMLP
from src.zifm.gate_calibration import GateCalibration
from src.zifm.positive_transform import LogPositiveTransform


def _apply_y_transform(
    y: torch.Tensor,
    log_transform: LogPositiveTransform | None,
    *,
    log_positive: bool = False,
    tail_scale: float = 1.0,
) -> torch.Tensor:
    if log_transform is not None:
        return log_transform.forward(y)
    if log_positive:
        return torch.log1p(y / tail_scale)
    if tail_scale != 1.0:
        return y / tail_scale
    return y


def _inverse_y_transform(
    z: torch.Tensor,
    log_transform: LogPositiveTransform | None,
    *,
    log_positive: bool = False,
    tail_scale: float = 1.0,
) -> torch.Tensor:
    if log_transform is not None:
        return log_transform.inverse(z)
    if log_positive:
        return torch.expm1(z) * tail_scale
    if tail_scale != 1.0:
        return z * tail_scale
    return z


# Backward-compatible aliases used by diagnostics
def _transform_positive(
    y: torch.Tensor,
    log_positive: bool,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
) -> torch.Tensor:
    return _apply_y_transform(
        y, log_transform, log_positive=log_positive, tail_scale=tail_scale
    )


def _inv_log_positive(
    y: torch.Tensor,
    log_positive: bool,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
) -> torch.Tensor:
    return _inverse_y_transform(
        y, log_transform, log_positive=log_positive, tail_scale=tail_scale
    )


def cfm_loss(
    velocity: VelocityMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    positive_only: bool = False,
    log_positive: bool = False,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
) -> torch.Tensor:
    """Conditional flow matching on Gaussian path."""
    if positive_only:
        mask = (y.squeeze(-1) > 0)
        if mask.sum() == 0:
            return torch.tensor(0.0, device=x.device, requires_grad=True)
        x, y = x[mask], y[mask]

    y = _apply_y_transform(
        y, log_transform, log_positive=log_positive, tail_scale=tail_scale
    )

    y0 = torch.randn_like(y)
    t = torch.rand(y.shape[0], device=y.device)
    t_view = t.view(-1, 1)
    y_t = t_view * y + (1.0 - t_view) * y0
    target_v = y - y0
    pred_v = velocity(t, y_t, x)
    return F.mse_loss(pred_v, target_v)


def gate_loss(gate: ZeroGateMLP, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    target = (y.squeeze(-1) <= 0).float()
    logits = gate(x)
    return F.binary_cross_entropy_with_logits(logits, target)


@torch.no_grad()
def integrate_velocity(
    velocity: VelocityMLP,
    x: torch.Tensor,
    y_init: torch.Tensor,
    steps: int,
) -> tuple[torch.Tensor, int]:
    """Euler ODE integration from t=0 to t=1."""
    dt = 1.0 / steps
    y = y_init.clone()
    t = torch.zeros(y.shape[0], device=y.device)
    for _ in range(steps):
        v = velocity(t, y, x)
        y = y + dt * v
        t = t + dt
    return y, steps


def gate_prob_zero(
    gate: ZeroGateMLP,
    x: torch.Tensor,
    calibration: GateCalibration | None = None,
) -> torch.Tensor:
    logits = gate(x)
    if calibration is None or calibration.method == "none":
        return torch.sigmoid(logits)
    return calibration.prob_zero(logits)


@torch.no_grad()
def sample_zifm(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    x: torch.Tensor,
    steps: int = 50,
    log_positive: bool = False,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
    calibration: GateCalibration | None = None,
    p0_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, int]:
    t0 = time.perf_counter()
    p0 = p0_override if p0_override is not None else gate_prob_zero(gate, x, calibration)
    bern = torch.rand_like(p0) < p0
    y_noise = torch.randn(x.shape[0], 1, device=x.device)
    y_pos, nfe = integrate_velocity(velocity, x, y_noise, steps)
    y_pos = _inverse_y_transform(
        y_pos, log_transform, log_positive=log_positive, tail_scale=tail_scale
    )
    y = torch.where(bern.unsqueeze(-1), torch.zeros_like(y_pos), y_pos.clamp(min=0))
    elapsed = time.perf_counter() - t0
    return y, elapsed, nfe


@torch.no_grad()
def sample_cfm(
    velocity: VelocityMLP,
    x: torch.Tensor,
    steps: int = 50,
    log_positive: bool = False,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
) -> tuple[torch.Tensor, float, int]:
    """Vanilla CFM: always integrate, clip at 0."""
    t0 = time.perf_counter()
    y_noise = torch.randn(x.shape[0], 1, device=x.device)
    y, nfe = integrate_velocity(velocity, x, y_noise, steps)
    y = _inverse_y_transform(
        y, log_transform, log_positive=log_positive, tail_scale=tail_scale
    ).clamp(min=0)
    elapsed = time.perf_counter() - t0
    return y, elapsed, nfe


def train_epoch_zifm(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    loader,
    opt_gate: torch.optim.Optimizer,
    opt_vel: torch.optim.Optimizer,
    device: torch.device,
    lambda_gate: float = 1.0,
    lambda_cfm: float = 1.0,
    log_positive: bool = False,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
) -> dict[str, float]:
    gate.train()
    velocity.train()
    total_g, total_v, n = 0.0, 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        lg = gate_loss(gate, xb, yb) * lambda_gate
        lv = cfm_loss(
            velocity, xb, yb,
            positive_only=True,
            log_positive=log_positive,
            tail_scale=tail_scale,
            log_transform=log_transform,
        ) * lambda_cfm
        opt_gate.zero_grad()
        lg.backward()
        opt_gate.step()
        opt_vel.zero_grad()
        lv.backward()
        opt_vel.step()
        bs = xb.shape[0]
        total_g += lg.item() * bs
        total_v += lv.item() * bs
        n += bs
    return {"gate_loss": total_g / n, "cfm_loss": total_v / n}


def train_epoch_vanilla(
    velocity: VelocityMLP,
    loader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    log_positive: bool = False,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
) -> dict[str, float]:
    velocity.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = cfm_loss(
            velocity, xb, yb,
            positive_only=False,
            log_positive=log_positive,
            tail_scale=tail_scale,
            log_transform=log_transform,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        bs = xb.shape[0]
        total += loss.item() * bs
        n += bs
    return {"cfm_loss": total / n}


@torch.no_grad()
def sample_zifm_multi(
    gate: ZeroGateMLP,
    velocity: VelocityMLP,
    x: torch.Tensor,
    k: int,
    steps: int = 50,
    log_positive: bool = False,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
    batch_size: int = 512,
    calibration: GateCalibration | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw K samples per row of x. Returns (n, K) numpy array and (calibrated) gate p0."""
    gate.eval()
    velocity.eval()
    n = x.shape[0]
    p0_all = gate_prob_zero(gate, x, calibration).cpu().numpy()
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        p0_b = torch.from_numpy(p0_all[start:end]).to(x.device, dtype=x.dtype)
        nb = xb.shape[0]
        x_rep = xb.repeat_interleave(k, dim=0)
        p0_rep = p0_b.repeat_interleave(k)
        y, _, _ = sample_zifm(
            gate, velocity, x_rep, steps=steps,
            log_positive=log_positive,
            tail_scale=tail_scale,
            log_transform=log_transform,
            p0_override=p0_rep,
        )
        chunks.append(y.view(nb, k).cpu().numpy())
    return np.concatenate(chunks, axis=0), p0_all


@torch.no_grad()
def sample_cfm_multi(
    velocity: VelocityMLP,
    x: torch.Tensor,
    k: int,
    steps: int = 50,
    log_positive: bool = False,
    tail_scale: float = 1.0,
    log_transform: LogPositiveTransform | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    """Draw K samples per row of x. Returns (n, K) numpy array."""
    velocity.eval()
    n = x.shape[0]
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        nb = xb.shape[0]
        x_rep = xb.repeat_interleave(k, dim=0)
        y, _, _ = sample_cfm(
            velocity, x_rep, steps=steps,
            log_positive=log_positive,
            tail_scale=tail_scale,
            log_transform=log_transform,
        )
        chunks.append(y.view(nb, k).cpu().numpy())
    return np.concatenate(chunks, axis=0)

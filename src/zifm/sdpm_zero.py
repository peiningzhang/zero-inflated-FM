"""Optional SDPM-style continuous zero latent for ablation (does not replace Bernoulli by default)."""

from __future__ import annotations

import torch

from src.zifm.gate_calibration import GateCalibration


@torch.no_grad()
def continuous_zero_mask(
    logits: torch.Tensor,
    calibration: GateCalibration | None = None,
    *,
    temperature: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Sample soft zero weight s in (0,1): s = sigmoid((logit(p0) + eps) / T), eps ~ N(0,1).
    Used as ablation; inference still thresholds at 0.5 for y unless soft mixing enabled.
    """
    if calibration is None or calibration.method == "none":
        p0 = torch.sigmoid(logits)
    else:
        p0 = calibration.prob_zero(logits)
    logit = torch.logit(p0.clamp(1e-5, 1 - 1e-5))
    eps = torch.randn(logit.shape, device=logit.device, generator=rng)
    s = torch.sigmoid((logit + eps) / float(temperature))
    return s


@torch.no_grad()
def bernoulli_zero_mask(
    logits: torch.Tensor,
    calibration: GateCalibration | None = None,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    if calibration is None or calibration.method == "none":
        p0 = torch.sigmoid(logits)
    else:
        p0 = calibration.prob_zero(logits)
    u = torch.rand(p0.shape, device=p0.device, generator=rng)
    return (u < p0).float()

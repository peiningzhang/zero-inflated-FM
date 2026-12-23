"""Joint sampling: ZIFM Bernoulli gate + cascade ZIFM-style positive FM (no low-res gate)."""

from __future__ import annotations

import numpy as np
import torch

from src.zi_tabcascade.condition_encoder import to_tensor
from src.zi_tabcascade.tail_calibration import TailCalibration
from src.zi_tabcascade.zifm_positive_fm import ZifmPositiveFM
from src.zifm.frozen_sampler import FrozenZIFMSampler


@torch.no_grad()
def sample_y_multisample_zifm_gate(
    highres: ZifmPositiveFM,
    x: np.ndarray | torch.Tensor,
    zifm_gate: FrozenZIFMSampler,
    *,
    k: int,
    steps: int = 50,
    batch_size: int = 512,
    device: torch.device | None = None,
    tail_cal: TailCalibration | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw (n, k) samples: P(zero) from frozen ZIFM gate; positive branch from highres FM on raw X.

    Does not use cascade low-res p(B|X).
    """
    if device is None:
        device = next(highres.parameters()).device
    xt = x if isinstance(x, torch.Tensor) else to_tensor(x, device)
    n = xt.shape[0]
    p0_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = xt[start:end]
        nb = xb.shape[0]
        p0 = zifm_gate.prob_zero(xb)
        p0_chunks.append(p0.cpu().numpy())

        x_rep = xb.repeat_interleave(k, dim=0)
        p0_rep = p0.repeat_interleave(k)
        is_zero = torch.rand_like(p0_rep) < p0_rep

        z = highres.sample_z(x_rep, None, steps=steps, tail_cal=tail_cal)
        y = highres.inv_y(z, tail_cal=tail_cal)
        y = torch.where(is_zero, torch.zeros_like(y), y)
        y_chunks.append(y.view(nb, k).cpu().numpy())

    return np.concatenate(y_chunks, axis=0), np.concatenate(p0_chunks, axis=0)

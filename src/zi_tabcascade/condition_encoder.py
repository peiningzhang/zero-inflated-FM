"""Condition encoding: X is already ZIFM-preprocessed; optional torch tensor conversion."""

from __future__ import annotations

import numpy as np
import torch


def to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32, device=device)

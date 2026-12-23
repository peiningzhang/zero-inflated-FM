"""Frozen ZIFM sampler used as residual shortcut/base generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.zifm.flow import gate_prob_zero, integrate_velocity
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import LogPositiveTransform, load_log_transform


class FrozenZIFMSampler:
    """Load and freeze a trained ZIFM checkpoint for base sampling."""

    def __init__(
        self,
        gate: nn.Module,
        velocity: nn.Module,
        *,
        log_positive: bool,
        tail_scale: float,
        log_transform: LogPositiveTransform | None = None,
        calibration: GateCalibration | None = None,
    ):
        self.gate = gate.eval()
        self.velocity = velocity.eval()
        self.log_positive = bool(log_positive)
        self.tail_scale = float(tail_scale)
        self.log_transform = log_transform
        self.calibration = calibration
        for p in self.gate.parameters():
            p.requires_grad_(False)
        for p in self.velocity.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_run(
        cls,
        root: Path,
        cfg_path: Path,
        ckpt_path: Path,
        device: torch.device,
        calibration_path: Path | None = None,
    ) -> "FrozenZIFMSampler":
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        gate, velocity, ckpt_meta = load_zifm_from_checkpoint(ckpt_path, cfg, device)
        run_dir = ckpt_path.parent
        log_transform = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=ckpt_meta)
        cal = None
        if calibration_path is None:
            calibration_path = root / cfg.get("run_dir", "") / "gate_calibration.json"
        if calibration_path.exists():
            cal = GateCalibration.load(calibration_path)
        return cls(
            gate,
            velocity,
            log_positive=bool(cfg.get("log_positive", False)),
            tail_scale=float(cfg.get("tail_scale", 1.0)),
            log_transform=log_transform,
            calibration=cal,
        )

    @torch.no_grad()
    def prob_zero(self, x: torch.Tensor) -> torch.Tensor:
        return gate_prob_zero(self.gate, x, self.calibration)

    def _inv_transform(self, y: torch.Tensor) -> torch.Tensor:
        if self.log_transform is not None:
            return self.log_transform.inverse(y)
        if self.log_positive:
            return torch.expm1(y) * self.tail_scale
        if self.tail_scale != 1.0:
            return y * self.tail_scale
        return y

    @torch.no_grad()
    def sample_positive_base(
        self,
        x: torch.Tensor,
        n_draws: int = 1,
        steps: int = 50,
    ) -> torch.Tensor:
        """Return positive-only base samples shaped (n, n_draws)."""
        n = x.shape[0]
        x_rep = x.repeat_interleave(n_draws, dim=0)
        y0 = torch.randn(x_rep.shape[0], 1, device=x.device)
        y_pos, _ = integrate_velocity(self.velocity, x_rep, y0, steps)
        y_pos = self._inv_transform(y_pos).clamp(min=0)
        return y_pos.view(n, n_draws)

    @torch.no_grad()
    def sample_joint(
        self,
        x: torch.Tensor,
        n_draws: int = 1,
        steps: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return joint samples and calibrated p0.
        y shape: (n, n_draws)
        p0 shape: (n,)
        """
        p0 = self.prob_zero(x)
        y_pos = self.sample_positive_base(x, n_draws=n_draws, steps=steps)
        p0_rep = p0.unsqueeze(1).expand(-1, n_draws)
        is_zero = torch.rand_like(p0_rep) < p0_rep
        y = torch.where(is_zero, torch.zeros_like(y_pos), y_pos)
        return y, p0

    @torch.no_grad()
    def sample_numpy(
        self,
        x: torch.Tensor,
        n_draws: int = 1,
        steps: int = 50,
    ) -> tuple[np.ndarray, np.ndarray]:
        y, p0 = self.sample_joint(x, n_draws=n_draws, steps=steps)
        return y.cpu().numpy(), p0.cpu().numpy()

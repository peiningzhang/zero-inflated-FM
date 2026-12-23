"""Positive-value log transform: z = log1p(y / scale), optionally standardized on train data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class LogPositiveTransform:
    """z_raw = log1p(y / tail_scale); z = (z_raw - mu) / sigma when standardized."""

    tail_scale: float = 2.0
    mu: float = 0.0
    sigma: float = 1.0
    standardized: bool = False

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        z = torch.log1p(y / self.tail_scale)
        if self.standardized:
            z = (z - self.mu) / self.sigma
        return z

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        if self.standardized:
            z = z * self.sigma + self.mu
        return torch.expm1(z) * self.tail_scale

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> LogPositiveTransform | None:
        if not data:
            return None
        return cls(
            tail_scale=float(data.get("tail_scale", 2.0)),
            mu=float(data.get("mu", 0.0)),
            sigma=float(max(float(data.get("sigma", 1.0)), 1e-6)),
            standardized=bool(data.get("standardized", False)),
        )

    @classmethod
    def legacy(cls, tail_scale: float = 2.0) -> LogPositiveTransform:
        """Previous behavior: z = log1p(y / tail_scale) without standardization."""
        return cls(tail_scale=float(tail_scale), mu=0.0, sigma=1.0, standardized=False)

    @classmethod
    def fit_from_positive(cls, y: np.ndarray, tail_scale: float = 2.0) -> LogPositiveTransform:
        """Fit mu, sigma on training positive units: z_raw = log1p(y / tail_scale)."""
        yv = np.asarray(y, dtype=np.float64).reshape(-1)
        pos = yv[yv > 0]
        if len(pos) == 0:
            raise ValueError("No positive training values to fit log transform stats.")
        z_raw = np.log1p(pos / float(tail_scale))
        mu = float(z_raw.mean())
        sigma = float(max(z_raw.std(ddof=0), 1e-6))
        return cls(
            tail_scale=float(tail_scale),
            mu=mu,
            sigma=sigma,
            standardized=True,
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))


def resolve_log_transform(cfg: dict, train_y: np.ndarray | None = None) -> LogPositiveTransform | None:
    """Build transform from config; requires train_y when log_standardize is enabled."""
    if not bool(cfg.get("log_positive", False)):
        return None
    tail_scale = float(cfg.get("tail_scale", 1.0))
    if bool(cfg.get("log_standardize", False)):
        if train_y is None:
            raise ValueError("log_standardize=true requires training labels to fit mu/sigma.")
        return LogPositiveTransform.fit_from_positive(train_y, tail_scale=tail_scale)
    return LogPositiveTransform.legacy(tail_scale=tail_scale)


def load_log_transform(
    cfg: dict,
    run_dir: Path | None = None,
    checkpoint_meta: dict | None = None,
) -> LogPositiveTransform | None:
    """Load transform from checkpoint meta, run_dir JSON, or legacy cfg flags."""
    if checkpoint_meta and "log_transform" in checkpoint_meta:
        t = LogPositiveTransform.from_dict(checkpoint_meta["log_transform"])
        if t is not None:
            return t
    if run_dir is not None:
        p = run_dir / "log_transform.json"
        if p.exists():
            return LogPositiveTransform.from_dict(json.loads(p.read_text()))
    if not bool(cfg.get("log_positive", False)):
        return None
    if bool(cfg.get("log_standardize", False)):
        raise ValueError(
            "log_standardize requires log_transform.json or checkpoint log_transform metadata."
        )
    return LogPositiveTransform.legacy(tail_scale=float(cfg.get("tail_scale", 1.0)))

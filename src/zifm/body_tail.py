"""Body (frozen logstd ZIFM) + conditional tail exceedance mixture."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mlp import MLP
from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.frozen_sampler import FrozenZIFMSampler
from src.zifm.positive_transform import LogPositiveTransform, load_log_transform


@dataclass
class BodyTailCalibration:
    threshold: float
    quantile_level: float = 0.9
    mass_multiplier: float = 1.0
    severity_scale: float = 1.0
    method: str = "val_grid"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BodyTailCalibration:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))


class TailExceedanceHead(nn.Module):
    """P(Y > threshold | X) and log excess severity E[log(Y/T) | exceed]."""

    def __init__(self, x_dim: int, hidden: int = 128):
        super().__init__()
        self.logit = MLP(x_dim, hidden, 1, layers=3)
        self.log_severity = MLP(x_dim, hidden, 1, layers=3)

    def prob_exceed(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(x).squeeze(-1))

    def severity(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.log_severity(x).squeeze(-1)) + 1e-3


def fit_threshold(y_train: np.ndarray, level: float = 0.9) -> float:
    pos = y_train.reshape(-1)
    pos = pos[pos > 0]
    return float(np.quantile(pos, level))


def train_tail_head(
    head: TailExceedanceHead,
    x: np.ndarray,
    y: np.ndarray,
    threshold: float,
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 512,
) -> list[dict]:
    pos = y > 0
    x_p, y_p = x[pos], y[pos]
    exceed = (y_p > threshold).astype(np.float32)
    xt = torch.from_numpy(x_p).to(device)
    yt = torch.from_numpy(exceed).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    history = []
    n = len(x_p)
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, eb = xt[idx], yt[idx]
            logits = head.logit(xb).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, eb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append({"epoch": ep, "bce": total / n})
    return history


def calibrate_body_tail(
    y_val: np.ndarray,
    body_samples: np.ndarray,
    x_val: np.ndarray,
    head: TailExceedanceHead,
    threshold: float,
    device: torch.device,
    mass_grid: list[float] | None = None,
    severity_grid: list[float] | None = None,
) -> tuple[BodyTailCalibration, list[dict]]:
    """Grid search tail mass + severity on validation multisamples."""
    mass_grid = mass_grid or [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    severity_grid = severity_grid or [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    x_t = torch.from_numpy(x_val).to(device)
    head.eval()
    y_val = y_val.reshape(-1)
    n, k = body_samples.shape
    rows = []
    best_cal = BodyTailCalibration(threshold=threshold)
    best_score = float("inf")
    for mm in mass_grid:
        for ss in severity_grid:
            adj = apply_body_tail_mixture(body_samples, x_val, head, threshold, mm, ss, device)
            m = compute_multisample_metrics(y_val, adj, gate_p0=None)
            tail = float(m.get("positive_tail_quantile_error", 1e9))
            rmse = float(m["mean_rmse"])
            score = tail + 0.01 * rmse
            row = {
                "mass_multiplier": mm,
                "severity_scale": ss,
                "mean_rmse": rmse,
                "positive_tail_quantile_error": tail,
                "positive_wasserstein": m.get("positive_wasserstein"),
                "zero_mass_error_pooled": m.get("zero_mass_error_pooled"),
            }
            rows.append(row)
            if m["zero_mass_error_pooled"] <= 0.02 and score < best_score:
                best_score = score
                best_cal = BodyTailCalibration(
                    threshold=threshold,
                    mass_multiplier=mm,
                    severity_scale=ss,
                )
    return best_cal, rows


@torch.no_grad()
def apply_body_tail_mixture(
    samples: np.ndarray,
    x: np.ndarray,
    head: TailExceedanceHead,
    threshold: float,
    mass_mult: float,
    severity_scale: float,
    device: torch.device,
) -> np.ndarray:
    out = samples.copy()
    x_t = torch.from_numpy(x).to(device)
    head.eval()
    with torch.no_grad():
        sev = head.severity(x_t).cpu().numpy()
        p_ex = head.prob_exceed(x_t).cpu().numpy() * mass_mult
    p_ex = np.clip(p_ex, 0.0, 1.0)
    n, k = out.shape
    for i in range(n):
        for j in range(k):
            y = out[i, j]
            if y <= 0:
                continue
            if y <= threshold:
                if np.random.rand() < p_ex[i]:
                    u = np.random.exponential(scale=sev[i])
                    out[i, j] = threshold * (1.0 + severity_scale * max(u, 0.01))
            else:
                excess = (y - threshold) * severity_scale
                out[i, j] = threshold + excess
    return out


@torch.no_grad()
def sample_body_tail_joint(
    frozen: FrozenZIFMSampler,
    head: TailExceedanceHead,
    cal: BodyTailCalibration,
    x: torch.Tensor,
    k: int,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    y_joint, p0 = frozen.sample_joint(x, n_draws=k, steps=steps)
    y_np = y_joint.cpu().numpy() if torch.is_tensor(y_joint) else y_joint
    mixed = apply_body_tail_mixture(
        y_np, x.cpu().numpy(), head, cal.threshold,
        cal.mass_multiplier, cal.severity_scale, x.device,
    )
    return mixed, p0.cpu().numpy() if torch.is_tensor(p0) else p0

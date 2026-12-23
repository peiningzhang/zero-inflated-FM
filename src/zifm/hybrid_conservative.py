"""Conservative sample hybrid: shared gate draws, convex blend of cond_residual and dist_ft positive paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from src.zifm.cond_residual import (
    load_cond_residual_ckpt,
    residual_to_y,
)
from src.zifm.flow import gate_prob_zero, integrate_velocity
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


@dataclass
class HybridConservativeConfig:
    cond_run_dir: str = "runs/branches/cond_residual_meps"
    dist_run_dir: str = "runs/branches/dist_ft_meps"
    cond_config: str = "configs/branches/cond_residual_meps.yaml"
    dist_config: str = "configs/branches/dist_ft_meps.yaml"
    k: int = 200
    cond_steps: int = 50
    dist_steps: int = 20
    r_tail_scale: float = 1.0
    w_dist_grid: tuple[float, ...] = (
        0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25,
        0.275, 0.3, 0.325, 0.35, 0.375, 0.4,
    )
    rmse_slack: float = 0.01
    max_zero_pooled: float = 0.015
    max_w_dist: float = 0.15
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _positive_cond(
    velocity,
    moment,
    x_rep: torch.Tensor,
    steps: int,
    scale: float,
    r_tail_scale: float,
) -> torch.Tensor:
    mu, sigma = moment(x_rep)
    y_noise = torch.randn(x_rep.shape[0], 1, device=x_rep.device)
    r, _ = integrate_velocity(velocity, x_rep, y_noise, steps)
    return residual_to_y(r, mu, sigma, scale, r_tail_scale=r_tail_scale).clamp(min=0)


def _positive_dist(
    velocity,
    x_rep: torch.Tensor,
    steps: int,
    log_transform,
    log_positive: bool,
    tail_scale: float,
) -> torch.Tensor:
    y_noise = torch.randn(x_rep.shape[0], 1, device=x_rep.device)
    y_pos, _ = integrate_velocity(velocity, x_rep, y_noise, steps)
    if log_transform is not None:
        y_pos = log_transform.inverse(y_pos)
    elif log_positive:
        from src.zifm.flow import _inverse_y_transform

        y_pos = _inverse_y_transform(y_pos, None, log_positive=True, tail_scale=tail_scale)
    return y_pos.clamp(min=0)


@torch.no_grad()
def sample_hybrid_conservative_multi(
    cond_gate,
    cond_velocity,
    cond_moment,
    dist_gate,
    dist_velocity,
    x: torch.Tensor,
    k: int,
    cond_steps: int,
    dist_steps: int,
    scale: float,
    cond_cal: GateCalibration | None,
    dist_log_transform,
    dist_log_positive: bool,
    dist_tail_scale: float,
    w_dist: float,
    r_tail_scale: float = 1.0,
    batch_size: int = 512,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend positive FM paths; shared Bernoulli u from cond gate p0.

    y = 0 if u < p0 else (1 - w_dist) * y_cond + w_dist * y_dist.
    """
    cond_gate.eval()
    cond_velocity.eval()
    cond_moment.eval()
    dist_velocity.eval()

    n = x.shape[0]
    p0 = gate_prob_zero(cond_gate, x, cond_cal).cpu().numpy()
    gen = torch.Generator(device=x.device)
    gen.manual_seed(int(seed))

    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        nb = xb.shape[0]
        p0_b = torch.from_numpy(p0[start:end]).to(x.device, dtype=xb.dtype)
        u = torch.rand(nb, k, device=x.device, generator=gen)
        bern = u < p0_b.unsqueeze(1)

        x_rep = xb.repeat_interleave(k, dim=0)
        y_cond = _positive_cond(
            cond_velocity, cond_moment, x_rep, cond_steps, scale, r_tail_scale
        ).view(nb, k)
        y_dist = _positive_dist(
            dist_velocity,
            x_rep,
            dist_steps,
            dist_log_transform,
            dist_log_positive,
            dist_tail_scale,
        ).view(nb, k)

        blend = (1.0 - w_dist) * y_cond + w_dist * y_dist
        y = torch.where(bern, torch.zeros_like(blend), blend)
        chunks.append(y.cpu().numpy())

    return np.concatenate(chunks, axis=0), p0


@torch.no_grad()
def sample_hybrid_positive_cache(
    cond_gate,
    cond_velocity,
    cond_moment,
    dist_velocity,
    x: torch.Tensor,
    k: int,
    cond_steps: int,
    dist_steps: int,
    scale: float,
    cond_cal: GateCalibration | None,
    dist_log_transform,
    dist_log_positive: bool,
    dist_tail_scale: float,
    r_tail_scale: float = 1.0,
    batch_size: int = 512,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cache (n,k) cond/dist positive paths, gate u, and p0 for fast w grid."""
    cond_gate.eval()
    cond_velocity.eval()
    cond_moment.eval()
    dist_velocity.eval()

    n = x.shape[0]
    p0 = gate_prob_zero(cond_gate, x, cond_cal).cpu().numpy()
    gen = torch.Generator(device=x.device)
    gen.manual_seed(int(seed))

    y_cond_chunks, y_dist_chunks, u_chunks = [], [], []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x[start:end]
        nb = xb.shape[0]
        u = torch.rand(nb, k, device=x.device, generator=gen)
        x_rep = xb.repeat_interleave(k, dim=0)
        y_cond = _positive_cond(
            cond_velocity, cond_moment, x_rep, cond_steps, scale, r_tail_scale
        ).view(nb, k)
        y_dist = _positive_dist(
            dist_velocity,
            x_rep,
            dist_steps,
            dist_log_transform,
            dist_log_positive,
            dist_tail_scale,
        ).view(nb, k)
        y_cond_chunks.append(y_cond.cpu().numpy())
        y_dist_chunks.append(y_dist.cpu().numpy())
        u_chunks.append(u.cpu().numpy())

    return (
        np.concatenate(y_cond_chunks, 0),
        np.concatenate(y_dist_chunks, 0),
        np.concatenate(u_chunks, 0),
        p0,
    )


def blend_cached_samples(
    y_cond: np.ndarray,
    y_dist: np.ndarray,
    u_gate: np.ndarray,
    p0: np.ndarray,
    w_dist: float,
    mode: str = "convex",
) -> np.ndarray:
    bern = u_gate < p0[:, None]
    if mode == "draw_split":
        n, k = y_cond.shape
        k_dist = int(round(float(w_dist) * k))
        k_dist = max(0, min(k, k_dist))
        out = y_cond.copy()
        if k_dist > 0:
            out[:, k - k_dist :] = y_dist[:, k - k_dist :]
        return np.where(bern, 0.0, out)
    blend = (1.0 - w_dist) * y_cond + w_dist * y_dist
    return np.where(bern, 0.0, blend)


def pick_w_dist(
    grid: list[dict[str, float]],
    cond_baseline: dict[str, float],
    dist_baseline: dict[str, float],
    *,
    rmse_slack: float = 0.01,
    max_zero_pooled: float = 0.015,
    max_w_dist: float = 0.15,
) -> tuple[float, dict[str, float], str]:
    """Pick w_dist (weight on dist_ft) with RMSE near cond and tail/Pos.W near dist."""
    cond_rmse = float(cond_baseline["mean_rmse"])
    dist_tail = float(dist_baseline.get("positive_tail_quantile_error", 1e9))
    dist_posw = float(dist_baseline.get("positive_wasserstein", 1e9))

    cond_tail = float(cond_baseline.get("positive_tail_quantile_error", 1e9))
    cond_posw = float(cond_baseline.get("positive_wasserstein", 1e9))

    feasible = [
        r
        for r in grid
        if float(r["w_dist"]) <= max_w_dist
        and float(r["w_dist"]) > 0.0
        and r["mean_rmse"] <= cond_rmse * (1.0 + rmse_slack)
        and r.get("zero_mass_error_pooled", 1.0) <= max_zero_pooled
        and float(r.get("positive_tail_quantile_error", 1e9)) <= dist_tail * 1.05
        and float(r.get("positive_wasserstein", 1e9)) <= dist_posw * 1.05
        and (
            float(r.get("positive_tail_quantile_error", 1e9)) < cond_tail
            or float(r.get("positive_wasserstein", 1e9)) < cond_posw
        )
    ]
    if feasible:
        best = max(feasible, key=lambda r: float(r["w_dist"]))
        return float(best["w_dist"]), best, "feasible_max_w_beats_cond_tail_or_posw"

    relaxed = [
        r
        for r in grid
        if float(r["w_dist"]) <= max_w_dist
        and r["mean_rmse"] <= cond_rmse * (1.0 + rmse_slack)
        and r.get("zero_mass_error_pooled", 1.0) <= max_zero_pooled
    ]
    if relaxed:
        best = min(
            relaxed,
            key=lambda r: (
                float(r.get("positive_tail_quantile_error", 1e9)),
                float(r.get("positive_wasserstein", 1e9)),
                float(r["mean_rmse"]),
            ),
        )
        return float(best["w_dist"]), best, "feasible_rmse_min_tail"

    def score(r: dict[str, float]) -> float:
        rmse_n = float(r["mean_rmse"]) / cond_rmse
        tail_n = float(r.get("positive_tail_quantile_error", 1e9)) / max(dist_tail, 1.0)
        pos_n = float(r.get("positive_wasserstein", 1e9)) / max(dist_posw, 1.0)
        zero_pen = max(0.0, float(r.get("zero_mass_error_pooled", 0)) - max_zero_pooled) * 50.0
        return 0.55 * rmse_n + 0.30 * tail_n + 0.15 * pos_n + zero_pen

    best = min(grid, key=score)
    return float(best["w_dist"]), best, "composite_fallback"


def load_hybrid_models(
    cond_cfg: dict,
    dist_cfg: dict,
    device: torch.device,
    root_path,
):
    import yaml
    from pathlib import Path

    root = Path(root_path)
    cond_run = root / cond_cfg["run_dir"]
    dist_run = root / dist_cfg["run_dir"]

    hidden = int(cond_cfg.get("hidden", 256))
    cond_gate, cond_velocity, cond_moment, cond_meta = load_cond_residual_ckpt(
        cond_run / "checkpoint.pt", device, hidden
    )
    scale = float(cond_meta.get("tail_scale", cond_cfg.get("tail_scale", 2.0)))
    cond_cal = None
    cal_path = cond_run / "gate_calibration.json"
    if cal_path.exists():
        cond_cal = GateCalibration.load(cal_path)

    init_cfg = dist_cfg
    init_path = dist_run / "config.yaml"
    if init_path.exists():
        init_cfg = {**dist_cfg, **yaml.safe_load(open(init_path))}
    dist_gate, dist_velocity, dist_meta = load_zifm_from_checkpoint(
        dist_run / "checkpoint.pt", init_cfg, device
    )
    dist_log_t = load_log_transform(init_cfg, run_dir=dist_run, checkpoint_meta=dist_meta)
    dist_log_positive = bool(init_cfg.get("log_positive", False))
    dist_tail_scale = float(init_cfg.get("tail_scale", 2.0))

    return {
        "cond_gate": cond_gate,
        "cond_velocity": cond_velocity,
        "cond_moment": cond_moment,
        "dist_gate": dist_gate,
        "dist_velocity": dist_velocity,
        "scale": scale,
        "cond_cal": cond_cal,
        "dist_log_transform": dist_log_t,
        "dist_log_positive": dist_log_positive,
        "dist_tail_scale": dist_tail_scale,
        "r_tail_scale": float(
            cond_meta.get("inference_r_tail_scale", cond_cfg.get("inference_r_tail_scale", 1.0))
        ),
    }

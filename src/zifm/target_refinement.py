"""SDPM-inspired post-hoc target-space refinement in standardized log coordinates."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.positive_transform import LogPositiveTransform

RefineMethod = Literal["none", "affine", "piecewise_affine", "quantile_match"]


@dataclass
class TargetRefinement:
    method: RefineMethod = "none"
    # affine: z' = a * z + b
    a: float = 1.0
    b: float = 0.0
    # piecewise_affine on z with knots at positive training/val quantiles
    breakpoints: list[float] | None = None
    segment_a: list[float] | None = None
    segment_b: list[float] | None = None
    # quantile_match: knots in z-space
    sample_quantiles: list[float] | None = None
    target_quantiles: list[float] | None = None
    match_levels: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TargetRefinement:
        if not data or data.get("method", "none") == "none":
            return cls(method="none")
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> TargetRefinement:
        return cls.from_dict(json.loads(path.read_text()))


def y_to_z(y: np.ndarray, transform: LogPositiveTransform) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    z_raw = np.log1p(np.maximum(y, 0.0) / transform.tail_scale)
    if transform.standardized:
        return (z_raw - transform.mu) / transform.sigma
    return z_raw


def z_to_y(z: np.ndarray, transform: LogPositiveTransform) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if transform.standardized:
        z = z * transform.sigma + transform.mu
    return np.expm1(z) * transform.tail_scale


def _apply_z_refinement(z: np.ndarray, ref: TargetRefinement) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64).copy()
    if ref.method == "none":
        return z
    if ref.method == "affine":
        return ref.a * z + ref.b
    if ref.method == "piecewise_affine":
        bp = np.asarray(ref.breakpoints, dtype=np.float64)
        a = np.asarray(ref.segment_a, dtype=np.float64)
        b = np.asarray(ref.segment_b, dtype=np.float64)
        out = np.empty_like(z)
        m0 = z <= bp[0]
        m1 = (z > bp[0]) & (z <= bp[1])
        m2 = z > bp[1]
        out[m0] = a[0] * z[m0] + b[0]
        out[m1] = a[1] * z[m1] + b[1]
        out[m2] = a[2] * z[m2] + b[2]
        return out
    if ref.method == "quantile_match":
        sq = np.asarray(ref.sample_quantiles, dtype=np.float64)
        tq = np.asarray(ref.target_quantiles, dtype=np.float64)
        return np.interp(z, sq, tq, left=tq[0], right=tq[-1])
    raise ValueError(f"Unknown refinement method: {ref.method}")


def apply_target_refinement(
    samples: np.ndarray,
    transform: LogPositiveTransform,
    ref: TargetRefinement,
) -> np.ndarray:
    """Refine positive entries in (n, K) sample array in z-space."""
    if ref.method == "none":
        return samples
    out = samples.copy()
    pos = out > 0
    if not pos.any():
        return out
    z = y_to_z(out[pos], transform)
    z = _apply_z_refinement(z, ref)
    out[pos] = np.maximum(z_to_y(z, transform), 0.0)
    return out


def _positive_z_pool(y: np.ndarray, transform: LogPositiveTransform) -> np.ndarray:
    yv = y.reshape(-1)
    return y_to_z(yv[yv > 0], transform)


def _score_val(
    y_val: np.ndarray,
    samples: np.ndarray,
    gate_p0: np.ndarray | None,
    *,
    max_zero_pooled: float,
) -> dict[str, float]:
    m = compute_multisample_metrics(y_val, samples, gate_p0=gate_p0)
    m["feasible"] = float(m["zero_mass_error_pooled"] <= max_zero_pooled)
    return m


def fit_affine(
    y_val: np.ndarray,
    samples: np.ndarray,
    transform: LogPositiveTransform,
    *,
    a_grid: np.ndarray | None = None,
    b_grid: np.ndarray | None = None,
    max_zero_pooled: float = 0.015,
) -> tuple[TargetRefinement, dict]:
    a_grid = a_grid if a_grid is not None else np.linspace(0.85, 1.15, 25)
    b_grid = b_grid if b_grid is not None else np.linspace(-0.5, 0.5, 41)
    best_ref = TargetRefinement(method="affine", a=1.0, b=0.0)
    best_m: dict | None = None
    grid_rows = []
    for a in a_grid:
        for b in b_grid:
            ref = TargetRefinement(method="affine", a=float(a), b=float(b))
            adj = apply_target_refinement(samples, transform, ref)
            m = _score_val(y_val, adj, None, max_zero_pooled=max_zero_pooled)
            row = {"a": float(a), "b": float(b), **{k: m[k] for k in (
                "mean_rmse", "mean_mae", "zero_mass_error_pooled",
                "positive_wasserstein", "positive_tail_quantile_error", "feasible",
            )}}
            grid_rows.append(row)
            if not m["feasible"]:
                continue
            if best_m is None:
                best_m, best_ref = m, ref
                continue
            if m["positive_tail_quantile_error"] < best_m["positive_tail_quantile_error"]:
                best_m, best_ref = m, ref
            elif (
                m["positive_tail_quantile_error"] == best_m["positive_tail_quantile_error"]
                and m["mean_rmse"] < best_m["mean_rmse"]
            ):
                best_m, best_ref = m, ref
    if best_m is None:
        best_row = min(grid_rows, key=lambda r: r["positive_tail_quantile_error"])
        best_ref = TargetRefinement(method="affine", a=best_row["a"], b=best_row["b"])
        best_m = best_row
    return best_ref, {"grid_size": len(grid_rows), "chosen": best_m, "method": "affine"}


def _segment_affine_from_moments(z_s: np.ndarray, z_t: np.ndarray) -> tuple[float, float]:
    """Per-segment a,b matching mean and std (SDPM-style moment alignment)."""
    if len(z_s) < 2:
        return 1.0, 0.0
    ms, ss = float(z_s.mean()), float(max(z_s.std(ddof=0), 1e-6))
    mt, st = float(z_t.mean()), float(max(z_t.std(ddof=0), 1e-6))
    a = st / ss
    b = mt - a * ms
    return float(np.clip(a, 0.85, 1.15)), float(np.clip(b, -0.5, 0.5))


def fit_piecewise_affine(
    y_val: np.ndarray,
    samples: np.ndarray,
    transform: LogPositiveTransform,
    *,
    max_zero_pooled: float = 0.015,
) -> tuple[TargetRefinement, dict]:
    z_truth = _positive_z_pool(y_val, transform)
    bp = [float(np.quantile(z_truth, q)) for q in (0.8, 0.95)]
    pos = samples > 0
    z_s = y_to_z(samples[pos], transform)
    # truth z per positive val unit (repeat for alignment pool)
    yv = y_val.reshape(-1)
    z_t_pool = y_to_z(yv[yv > 0], transform)

    def segment_mask(z: np.ndarray, i: int) -> np.ndarray:
        if i == 0:
            return z <= bp[0]
        if i == 1:
            return (z > bp[0]) & (z <= bp[1])
        return z > bp[1]

    a_list, b_list = [], []
    for i in range(3):
        ms = segment_mask(z_s, i)
        mt = segment_mask(z_t_pool, i)
        a_i, b_i = _segment_affine_from_moments(z_s[ms], z_t_pool[mt])
        a_list.append(a_i)
        b_list.append(b_i)

    ref = TargetRefinement(
        method="piecewise_affine",
        breakpoints=bp,
        segment_a=a_list,
        segment_b=b_list,
    )
    adj = apply_target_refinement(samples, transform, ref)
    m = _score_val(y_val, adj, None, max_zero_pooled=max_zero_pooled)
    return ref, {
        "chosen": m,
        "breakpoints": bp,
        "segment_a": a_list,
        "segment_b": b_list,
        "method": "piecewise_affine",
    }


def fit_quantile_match(
    y_val: np.ndarray,
    samples: np.ndarray,
    transform: LogPositiveTransform,
    *,
    levels: list[float] | None = None,
) -> tuple[TargetRefinement, dict]:
    levels = levels or [0.5, 0.9, 0.95, 0.99]
    z_truth = _positive_z_pool(y_val, transform)
    pos = samples > 0
    z_sample = y_to_z(samples[pos], transform)
    sq = [float(np.quantile(z_sample, q)) for q in levels]
    tq = [float(np.quantile(z_truth, q)) for q in levels]
    # enforce strict monotonicity for interp
    for i in range(1, len(sq)):
        sq[i] = max(sq[i], sq[i - 1] + 1e-6)
    for i in range(1, len(tq)):
        tq[i] = max(tq[i], tq[i - 1] + 1e-6)
    ref = TargetRefinement(
        method="quantile_match",
        match_levels=levels,
        sample_quantiles=sq,
        target_quantiles=tq,
    )
    adj = apply_target_refinement(samples, transform, ref)
    m = compute_multisample_metrics(y_val, adj)
    return ref, {"chosen": m, "levels": levels, "method": "quantile_match"}

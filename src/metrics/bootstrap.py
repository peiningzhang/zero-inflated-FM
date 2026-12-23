"""Unit bootstrap confidence intervals for multi-sample metrics."""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.metrics.branch_metrics import eval_branch_metrics


def bootstrap_metric_ci(
    y_true: np.ndarray,
    samples: np.ndarray,
    gate_p0: np.ndarray | None = None,
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
    metric_keys: tuple[str, ...] = (
        "mean_rmse",
        "mean_mae",
        "zero_mass_error_pooled",
        "positive_wasserstein",
        "positive_tail_quantile_error",
    ),
    metrics_fn: Callable[..., dict[str, float]] = eval_branch_metrics,
) -> dict[str, dict[str, float]]:
    """Nonparametric bootstrap over units (rows)."""
    y_true = y_true.reshape(-1)
    n = y_true.shape[0]
    rng = np.random.default_rng(seed)
    alpha = (1.0 - ci) / 2.0
    lo_q, hi_q = 100 * alpha, 100 * (1.0 - alpha)

    accum: dict[str, list[float]] = {k: [] for k in metric_keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        p0_b = gate_p0[idx] if gate_p0 is not None else None
        m = metrics_fn(y_true[idx], samples[idx], p0_b)
        for k in metric_keys:
            v = m.get(k)
            if v is not None and np.isfinite(v):
                accum[k].append(float(v))

    out: dict[str, dict[str, float]] = {}
    for k, vals in accum.items():
        if not vals:
            continue
        arr = np.asarray(vals)
        out[k] = {
            "point": float("nan"),
            "boot_mean": float(arr.mean()),
            "ci_low": float(np.percentile(arr, lo_q)),
            "ci_high": float(np.percentile(arr, hi_q)),
            "boot_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        }
    return out


def summarize_multi_seed(
    per_seed: list[dict[str, float]],
    metric_keys: tuple[str, ...],
    ci: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Across-seed mean and percentile interval (seed uncertainty)."""
    alpha = (1.0 - ci) / 2.0
    lo_q, hi_q = 100 * alpha, 100 * (1.0 - alpha)
    out: dict[str, dict[str, float]] = {}
    for k in metric_keys:
        vals = [float(m[k]) for m in per_seed if k in m and np.isfinite(m[k])]
        if not vals:
            continue
        arr = np.asarray(vals)
        out[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "ci_low": float(np.percentile(arr, lo_q)),
            "ci_high": float(np.percentile(arr, hi_q)),
        }
    return out

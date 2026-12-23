"""Multi-sample generative evaluation for conditional Y | X."""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.metrics.probabilistic import eval_probabilistic_metrics


def _quantile_errors(y_true: np.ndarray, samples: np.ndarray, levels: list[float]) -> dict[str, float]:
    """Per-unit sample quantile vs observed y (coverage-style)."""
    out = {}
    for alpha in levels:
        q_pred = np.quantile(samples, alpha, axis=1)
        out[f"quantile_mae_q{int(alpha * 100)}"] = float(np.mean(np.abs(q_pred - y_true)))
    return out


def _marginal_quantile_error(y_true: np.ndarray, samples_flat: np.ndarray, levels: list[float]) -> float:
    errs = []
    for alpha in levels:
        qt = float(np.quantile(y_true, alpha))
        qs = float(np.quantile(samples_flat, alpha))
        errs.append(abs(qs - qt))
    return float(np.mean(errs))


def compute_multisample_metrics(
    y_true: np.ndarray,
    samples: np.ndarray,
    gate_p0: np.ndarray | None = None,
    x: np.ndarray | None = None,
    quantile_levels: list[float] | None = None,
    n_subgroups: int = 4,
) -> dict[str, float]:
    """
    Args:
        y_true: (n,)
        samples: (n, K) draws per unit
        gate_p0: (n,) optional predicted P(Y=0|X)
    """
    y_true = y_true.reshape(-1)
    n, k = samples.shape
    levels = quantile_levels or [0.5, 0.9, 0.95, 0.99]

    cond_mean = samples.mean(axis=1)
    cond_median = np.quantile(samples, 0.5, axis=1)

    metrics: dict[str, float] = {
        "K": float(k),
        "n_test": float(n),
        "mean_rmse": float(np.sqrt(mean_squared_error(y_true, cond_mean))),
        "mean_mae": float(mean_absolute_error(y_true, cond_mean)),
        "median_rmse": float(np.sqrt(mean_squared_error(y_true, cond_median))),
        "median_mae": float(mean_absolute_error(y_true, cond_median)),
        "one_shot_rmse": float(np.sqrt(mean_squared_error(y_true, samples[:, 0]))),
        "one_shot_mae": float(mean_absolute_error(y_true, samples[:, 0])),
    }

    metrics.update(_quantile_errors(y_true, samples, levels))

    p0_true = (y_true <= 0).astype(float)
    frac_zero_per_unit = (samples <= 0).mean(axis=1)
    metrics["zero_mass_error_pooled"] = abs(float((samples <= 0).mean()) - float(p0_true.mean()))
    metrics["subgroup_zero_mass_error"] = float("nan")
    if x is not None and x.shape[0] == n:
        q = np.quantile(x[:, 0], np.linspace(0, 1, n_subgroups + 1))
        sg_errs = []
        cond_mean = samples.mean(axis=1)
        for i in range(n_subgroups):
            if i < n_subgroups - 1:
                mask = (x[:, 0] >= q[i]) & (x[:, 0] < q[i + 1])
            else:
                mask = (x[:, 0] >= q[i]) & (x[:, 0] <= q[i + 1])
            if mask.sum() == 0:
                continue
            pt = float(p0_true[mask].mean())
            pp = float((samples[mask] <= 0).mean())
            sg_errs.append(abs(pp - pt))
        if sg_errs:
            metrics["subgroup_zero_mass_error"] = float(np.mean(sg_errs))

    metrics["zero_mass_error_per_unit"] = float(np.mean(np.abs(frac_zero_per_unit - p0_true)))
    metrics["zero_brier_per_unit"] = float(np.mean((frac_zero_per_unit - p0_true) ** 2))

    if gate_p0 is not None:
        gate_p0 = gate_p0.reshape(-1)
        metrics["gate_brier"] = float(np.mean((gate_p0 - p0_true) ** 2))
        metrics["gate_zero_mass_error"] = float(np.abs(gate_p0.mean() - p0_true.mean()))
        metrics["p0_pred_gate"] = float(gate_p0.mean())
    metrics["p0_true"] = float(p0_true.mean())
    metrics["p0_pred_sample"] = float((samples <= 0).mean())

    samples_flat = samples.reshape(-1)
    pos_t = y_true[y_true > 0]
    pos_s = samples_flat[samples_flat > 0]
    if len(pos_t) > 1 and len(pos_s) > 1:
        metrics["positive_wasserstein"] = float(wasserstein_distance(pos_t, pos_s))
    else:
        metrics["positive_wasserstein"] = float("nan")

    metrics["marginal_quantile_error"] = _marginal_quantile_error(y_true, samples_flat, levels)

    tail_levels = [0.9, 0.95, 0.99]
    tail_errs = []
    for alpha in tail_levels:
        if len(pos_t) > 0 and len(pos_s) > 0:
            tail_errs.append(
                abs(float(np.quantile(pos_s, alpha)) - float(np.quantile(pos_t, alpha)))
            )
    metrics["positive_tail_quantile_error"] = float(np.mean(tail_errs)) if tail_errs else float("nan")

    metrics.update(eval_probabilistic_metrics(y_true, samples, gate_p0=gate_p0))

    return metrics

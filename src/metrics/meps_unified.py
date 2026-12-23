"""Unified MEPS final-candidate metrics: gate p0 for zero; samples for positive/RMSE."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from src.metrics.branch_metrics import positive_quantile_errors
from src.metrics.probabilistic import eval_probabilistic_metrics


def zero_label(y: np.ndarray) -> np.ndarray:
    """Binary label 1[y == 0]."""
    return (np.asarray(y).reshape(-1) == 0).astype(np.int32)


def gate_brier_score(p0: np.ndarray, y: np.ndarray) -> float:
    y_z = zero_label(y).astype(np.float64)
    p0 = np.asarray(p0).reshape(-1)
    return float(np.mean((p0 - y_z) ** 2))


def fit_f1_threshold(p0: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None) -> tuple[float, float]:
    """Maximize F1 on validation; returns (best_threshold, best_f1_val)."""
    y_z = zero_label(y)
    p0 = np.asarray(p0).reshape(-1)
    if grid is None:
        grid = np.arange(0.01, 1.0, 0.01)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        pred = (p0 >= t).astype(np.int32)
        if pred.sum() == 0 or pred.sum() == len(pred):
            continue
        f1 = float(f1_score(y_z, pred, zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def eval_gate_metrics(
    p0: np.ndarray,
    y: np.ndarray,
    f1_threshold: float,
) -> dict[str, float]:
    """Gate-only metrics using p0(x), not sample zero frequency."""
    y_z = zero_label(y)
    p0 = np.asarray(p0).reshape(-1)
    out: dict[str, float] = {
        "gate_brier": gate_brier_score(p0, y),
        "zero_mass_error_pooled": float(np.abs(p0.mean() - y_z.mean())),
        "p0_pred_gate": float(p0.mean()),
        "p0_true": float(y_z.mean()),
        "gate_f1_threshold": float(f1_threshold),
    }
    pred = (p0 >= f1_threshold).astype(np.int32)
    out["gate_f1"] = float(f1_score(y_z, pred, zero_division=0))
    if len(np.unique(y_z)) >= 2:
        out["gate_roc_auc"] = float(roc_auc_score(y_z, p0))
        out["gate_pr_auc"] = float(average_precision_score(y_z, p0))
    else:
        out["gate_roc_auc"] = float("nan")
        out["gate_pr_auc"] = float("nan")
    return out


def subgroup_zero_mass_error_gate(
    p0: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    n_subgroups: int = 4,
) -> float:
    """Mean over x-bins of |mean(p0) - mean(1[y==0])|."""
    y_z = zero_label(y)
    p0 = np.asarray(p0).reshape(-1)
    x = np.asarray(x)
    n = len(y_z)
    if x.shape[0] != n:
        return float("nan")
    q = np.quantile(x[:, 0], np.linspace(0, 1, n_subgroups + 1))
    errs = []
    for i in range(n_subgroups):
        if i < n_subgroups - 1:
            mask = (x[:, 0] >= q[i]) & (x[:, 0] < q[i + 1])
        else:
            mask = (x[:, 0] >= q[i]) & (x[:, 0] <= q[i + 1])
        if mask.sum() == 0:
            continue
        errs.append(abs(float(p0[mask].mean()) - float(y_z[mask].mean())))
    return float(np.mean(errs)) if errs else float("nan")


def positive_ks(y_true: np.ndarray, samples: np.ndarray) -> float:
    y_true = y_true.reshape(-1)
    flat = samples.reshape(-1)
    pos_t = y_true[y_true > 0]
    pos_s = flat[flat > 0]
    if len(pos_t) < 2 or len(pos_s) < 2:
        return float("nan")
    return float(ks_2samp(pos_t, pos_s, method="asymp").statistic)


def hybrid_nfe_per_draw(k: int, w_dist: float, cond_steps: int, dist_steps: int) -> float:
    k_dist = int(round(float(w_dist) * k))
    k_dist = max(0, min(k, k_dist))
    return float(((k - k_dist) * cond_steps + k_dist * dist_steps) / max(k, 1))


def zifm_nfe_per_draw(sample_steps: int) -> float:
    return float(sample_steps)


def eval_sampling_metrics(
    y_true: np.ndarray,
    samples: np.ndarray,
    gate_p0: np.ndarray,
    x: np.ndarray | None,
    f1_threshold: float,
) -> dict[str, float]:
    """Sample-based metrics + gate metrics (p0 only for zero classification)."""
    y_true = y_true.reshape(-1)
    n, k = samples.shape
    cond_mean = samples.mean(axis=1)
    samples_flat = samples.reshape(-1)

    out: dict[str, float] = {
        "K": float(k),
        "n": float(n),
        "mean_rmse": float(np.sqrt(mean_squared_error(y_true, cond_mean))),
        "mean_mae": float(mean_absolute_error(y_true, cond_mean)),
    }
    out.update(eval_gate_metrics(gate_p0, y_true, f1_threshold))
    if x is not None:
        out["subgroup_zero_mass_error"] = subgroup_zero_mass_error_gate(gate_p0, y_true, x)

    pos_t = y_true[y_true > 0]
    pos_s = samples_flat[samples_flat > 0]
    if len(pos_t) > 1 and len(pos_s) > 1:
        out["positive_wasserstein"] = float(wasserstein_distance(pos_t, pos_s))
        out["positive_ks"] = positive_ks(y_true, samples)
    else:
        out["positive_wasserstein"] = float("nan")
        out["positive_ks"] = float("nan")

    tail_levels = [0.9, 0.95, 0.99]
    tail_errs = []
    for alpha in tail_levels:
        if len(pos_t) > 0 and len(pos_s) > 0:
            tail_errs.append(
                abs(float(np.quantile(pos_s, alpha)) - float(np.quantile(pos_t, alpha)))
            )
    out["positive_tail_quantile_error"] = float(np.mean(tail_errs)) if tail_errs else float("nan")
    out.update(positive_quantile_errors(y_true, samples))

    # Diagnostic only — not for primary zero-gate reporting
    frac_zero = (samples <= 0).mean(axis=1)
    y_z = zero_label(y_true).astype(float)
    out["diagnostic_p0_pred_sample"] = float((samples <= 0).mean())
    out["diagnostic_zero_brier_sample_freq"] = float(np.mean((frac_zero - y_z) ** 2))

    out.update(eval_probabilistic_metrics(y_true, samples, gate_p0=gate_p0))

    return out


def summarize_across_seeds(per_seed: list[dict[str, float]], keys: tuple[str, ...]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = [float(m[key]) for m in per_seed if key in m and np.isfinite(m[key])]
        if not vals:
            continue
        arr = np.asarray(vals)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return out

"""Probabilistic forecast metrics: CRPS, pinball, coverage, zero log loss."""

from __future__ import annotations

import numpy as np


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, alpha: float) -> float:
    """Mean pinball loss at quantile level alpha."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    q = np.asarray(q_pred, dtype=np.float64).reshape(-1)
    diff = y - q
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def sample_crps(y_true: np.ndarray, samples: np.ndarray) -> float:
    """
    Sample-based CRPS per Gneiting & Raftery (2007):
    CRPS(F, y) = E|X - y| - 0.5 E|X - X'|
    """
    y = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
    s = np.asarray(samples, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] != y.shape[0]:
        raise ValueError(f"samples shape {s.shape} incompatible with y {y.shape}")
    term1 = np.mean(np.abs(s - y), axis=1)
    diffs = np.abs(s[:, :, None] - s[:, None, :])
    term2 = 0.5 * np.mean(diffs, axis=(1, 2))
    return float(np.mean(term1 - term2))


def interval_coverage(
    y_true: np.ndarray,
    samples: np.ndarray,
    level: float = 0.9,
) -> float:
    """Fraction of y in central [q_lo, q_hi] interval from sample quantiles."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(samples, dtype=np.float64)
    alpha_lo = (1.0 - level) / 2.0
    alpha_hi = 1.0 - alpha_lo
    q_lo = np.quantile(s, alpha_lo, axis=1)
    q_hi = np.quantile(s, alpha_hi, axis=1)
    return float(np.mean((y >= q_lo) & (y <= q_hi)))


def zero_log_loss(p0: np.ndarray, y: np.ndarray) -> float:
    """Bernoulli negative log-likelihood for label 1[y == 0]."""
    y_z = (np.asarray(y).reshape(-1) == 0).astype(np.float64)
    p = np.clip(np.asarray(p0, dtype=np.float64).reshape(-1), 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_z * np.log(p) + (1.0 - y_z) * np.log(1.0 - p)))


def tail_weighted_crps(
    y_true: np.ndarray,
    samples: np.ndarray,
    top_frac: float = 0.1,
) -> float:
    """CRPS weighted over units with y in top `top_frac` fraction."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(samples, dtype=np.float64)
    if len(y) == 0:
        return float("nan")
    thr = float(np.quantile(y, 1.0 - top_frac))
    mask = y >= thr
    if mask.sum() == 0:
        return float("nan")
    return sample_crps(y[mask], s[mask])


def top_decile_crps(y_true: np.ndarray, samples: np.ndarray) -> float:
    """CRPS on units with y >= 90th percentile."""
    return tail_weighted_crps(y_true, samples, top_frac=0.1)


def eval_probabilistic_metrics(
    y_true: np.ndarray,
    samples: np.ndarray,
    gate_p0: np.ndarray | None = None,
    pinball_levels: tuple[float, ...] = (0.5, 0.9, 0.95, 0.99),
) -> dict[str, float]:
    """Bundle probabilistic metrics for (n,) y and (n, K) samples."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(samples, dtype=np.float64)
    out: dict[str, float] = {
        "sample_crps": sample_crps(y, s),
        "coverage_80": interval_coverage(y, s, 0.8),
        "coverage_90": interval_coverage(y, s, 0.9),
        "tail_weighted_crps": tail_weighted_crps(y, s),
        "top_decile_crps": top_decile_crps(y, s),
    }
    for alpha in pinball_levels:
        q = np.quantile(s, alpha, axis=1)
        out[f"pinball_q{int(alpha * 100)}"] = pinball_loss(y, q, alpha)
    if gate_p0 is not None:
        out["zero_log_loss"] = zero_log_loss(gate_p0, y)
    return out

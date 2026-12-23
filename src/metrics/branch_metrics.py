"""Extended metrics for ZIFM branch experiments."""

from __future__ import annotations

import numpy as np

from src.metrics.multi_sample import compute_multisample_metrics


def positive_quantile_errors(
    y_true: np.ndarray,
    samples: np.ndarray,
    levels: tuple[float, ...] = (0.9, 0.95, 0.99),
) -> dict[str, float]:
    y_true = y_true.reshape(-1)
    flat = samples.reshape(-1)
    pos_t = y_true[y_true > 0]
    pos_s = flat[flat > 0]
    out = {}
    for a in levels:
        key = f"pos_q{int(a * 100)}_err"
        if len(pos_t) > 0 and len(pos_s) > 0:
            out[key] = float(abs(np.quantile(pos_s, a) - np.quantile(pos_t, a)))
        else:
            out[key] = float("nan")
    return out


def eval_branch_metrics(
    y_true: np.ndarray,
    samples: np.ndarray,
    gate_p0: np.ndarray | None = None,
) -> dict[str, float]:
    m = compute_multisample_metrics(y_true, samples, gate_p0=gate_p0)
    m.update(positive_quantile_errors(y_true, samples))
    return m

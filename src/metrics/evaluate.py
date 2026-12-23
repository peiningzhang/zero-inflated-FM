"""Evaluation metrics for zero-inflated generation."""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    x: np.ndarray,
    sample_time: float = 0.0,
    nfe: int = 0,
    n_subgroups: int = 4,
) -> dict[str, float]:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    eps = 1e-8

    p0_true = float((y_true <= 0).mean())
    p0_pred = float((y_pred <= 0).mean())
    zero_mass_error = abs(p0_pred - p0_true)

    # Subgroup by first covariate quartiles
    q = np.quantile(x[:, 0], np.linspace(0, 1, n_subgroups + 1))
    subgroup_errors = []
    for i in range(n_subgroups):
        if i < n_subgroups - 1:
            mask = (x[:, 0] >= q[i]) & (x[:, 0] < q[i + 1])
        else:
            mask = (x[:, 0] >= q[i]) & (x[:, 0] <= q[i + 1])
        if mask.sum() == 0:
            continue
        pt = float((y_true[mask] <= 0).mean())
        pp = float((y_pred[mask] <= 0).mean())
        subgroup_errors.append(abs(pp - pt))
    subgroup_zero_mass_error = float(np.mean(subgroup_errors)) if subgroup_errors else 0.0

    pos_t = y_true[y_true > 0]
    pos_p = y_pred[y_pred > 0]
    if len(pos_t) > 1 and len(pos_p) > 1:
        pos_wasserstein = float(wasserstein_distance(pos_t, pos_p))
    else:
        pos_wasserstein = float("nan")

    quantiles = [0.9, 0.95, 0.99]
    tail_errors = []
    for q in quantiles:
        qt = float(np.quantile(pos_t, q)) if len(pos_t) else 0.0
        qp = float(np.quantile(pos_p, q)) if len(pos_p) else 0.0
        tail_errors.append(abs(qp - qt))
    tail_quantile_error = float(np.mean(tail_errors)) if tail_errors else 0.0

    return {
        "zero_mass_error": zero_mass_error,
        "subgroup_zero_mass_error": subgroup_zero_mass_error,
        "positive_wasserstein": pos_wasserstein,
        "tail_quantile_error": tail_quantile_error,
        "sampling_time_sec": sample_time,
        "nfe": float(nfe),
        "p0_true": p0_true,
        "p0_pred": p0_pred,
    }

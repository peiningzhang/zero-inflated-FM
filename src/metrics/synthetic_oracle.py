"""Oracle recovery metrics for synthetic benchmarks."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance


def oracle_zero_mass_error(p0_pred: np.ndarray, p0_true: np.ndarray) -> float:
    return float(np.abs(np.mean(p0_pred) - np.mean(p0_true)))


def oracle_conditional_mean_error(
    y_true: np.ndarray,
    samples: np.ndarray,
    mu_oracle: np.ndarray,
) -> float:
    """|E[sample mean | Y>0 region] - E[mu_oracle | Y>0]| on positives."""
    y = y_true.reshape(-1)
    mu = mu_oracle.reshape(-1)
    mask = y > 0
    if mask.sum() == 0:
        return float("nan")
    pred_mean = samples[mask].mean(axis=1)
    return float(np.abs(pred_mean.mean() - np.expm1(mu[mask]).mean()))


def oracle_positive_wasserstein(
    y_true: np.ndarray,
    samples: np.ndarray,
    meta: dict,
    n_oracle_draws: int = 5000,
    seed: int = 0,
) -> float:
    """Wasserstein between positive samples and oracle draws."""
    rng = np.random.default_rng(seed)
    y = y_true.reshape(-1)
    pos_s = samples.reshape(-1)
    pos_s = pos_s[pos_s > 0]
    if len(pos_s) < 2:
        return float("nan")

    mu = meta["mu_pos_oracle"]
    sigma = meta["sigma_pos_oracle"]
    family = meta.get("pos_family", "lognormal")
    n = min(len(mu), n_oracle_draws)
    idx = rng.choice(len(mu), size=n, replace=True)
    if family == "lognormal":
        oracle = np.exp(rng.normal(mu[idx], sigma[idx]))
    elif family == "gamma":
        shape = np.clip(2.0 / (sigma[idx] ** 2 + 1e-6), 0.5, 20.0)
        scale = np.exp(mu[idx]) / shape
        oracle = rng.gamma(shape, scale)
    else:
        lam = np.exp(mu[idx])
        oracle = rng.poisson(lam) + rng.gamma(1.0, lam)
    return float(wasserstein_distance(y[y > 0], oracle))


def oracle_tail_quantile_bias(
    y_true: np.ndarray,
    samples: np.ndarray,
    levels: tuple[float, ...] = (0.9, 0.95, 0.99),
) -> dict[str, float]:
    y = y_true.reshape(-1)
    flat = samples.reshape(-1)
    pos_t = y[y > 0]
    pos_s = flat[flat > 0]
    out = {}
    for a in levels:
        key = f"oracle_tail_q{int(a * 100)}_bias"
        if len(pos_t) > 0 and len(pos_s) > 0:
            out[key] = float(abs(np.quantile(pos_s, a) - np.quantile(pos_t, a)))
        else:
            out[key] = float("nan")
    return out


def eval_oracle_recovery(
    y_true: np.ndarray,
    samples: np.ndarray,
    p0_pred: np.ndarray,
    meta: dict,
) -> dict[str, float]:
    out = {
        "oracle_zero_mass_error": oracle_zero_mass_error(p0_pred, meta["p0_oracle"]),
        "oracle_pos_wasserstein": oracle_positive_wasserstein(y_true, samples, meta),
    }
    out.update(oracle_tail_quantile_bias(y_true, samples))
    pos_t = y_true[y_true > 0]
    pos_s = samples.reshape(-1)
    pos_s = pos_s[pos_s > 0]
    if len(pos_t) > 1 and len(pos_s) > 1:
        out["oracle_pos_ks"] = float(ks_2samp(pos_t, pos_s).statistic)
    else:
        out["oracle_pos_ks"] = float("nan")
    out["oracle_cond_mean_err"] = oracle_conditional_mean_error(
        y_true, samples, meta["mu_pos_oracle"]
    )
    return out

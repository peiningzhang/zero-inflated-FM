"""Synthetic zero-inflated LogNormal benchmark: Y | X."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def generate_synthetic_v2(
    n_samples: int,
    x_dim: int = 5,
    seed: int = 0,
    zero_rate_scale: float = 1.0,
    pos_family: str = "lognormal",
    tail_heaviness: float = 0.4,
    sigma_x_dependent: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Parametric ZI DGP with x-dependent zero prob, positive mean, variance, tail.
    Returns (x, y, meta) with oracle functions evaluated on x.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_samples, x_dim)).astype(np.float32)
    logits = zero_rate_scale * (x[:, 0] * 0.8 + x[:, 1] * 0.5)
    p_zero = 1.0 / (1.0 + np.exp(-logits))
    is_zero = rng.uniform(size=n_samples) < p_zero
    mu = 0.5 + 0.3 * x[:, 2]
    if sigma_x_dependent:
        sigma = np.clip(tail_heaviness + 0.15 * x[:, 3], 0.15, 2.5)
    else:
        sigma = np.full(n_samples, tail_heaviness, dtype=np.float32)

    if pos_family == "lognormal":
        y_pos = np.exp(rng.normal(mu, sigma)).astype(np.float32)
    elif pos_family == "gamma":
        shape = np.clip(2.0 / (sigma**2 + 1e-6), 0.5, 20.0)
        scale = np.exp(mu) / shape
        y_pos = rng.gamma(shape, scale).astype(np.float32)
    elif pos_family == "tweedie":
        lam = np.exp(mu)
        y_pos = rng.poisson(lam).astype(np.float32) + rng.gamma(
            np.clip(1.0 / (sigma + 0.1), 0.5, 5.0),
            lam / np.clip(1.0 / (sigma + 0.1), 0.5, 5.0),
        ).astype(np.float32)
    else:
        raise ValueError(f"Unknown pos_family: {pos_family}")

    y = np.where(is_zero, 0.0, y_pos).astype(np.float32)
    meta = {
        "p0_oracle": p_zero.astype(np.float32),
        "mu_pos_oracle": mu.astype(np.float32),
        "sigma_pos_oracle": sigma.astype(np.float32),
        "pos_family": pos_family,
        "zero_rate_scale": zero_rate_scale,
        "tail_heaviness": tail_heaviness,
        "sigma_x_dependent": sigma_x_dependent,
    }
    return x, y, meta


def oracle_meta_from_x(
    x: np.ndarray,
    zero_rate_scale: float = 1.0,
    tail_heaviness: float = 0.4,
    sigma_x_dependent: bool = False,
    pos_family: str = "lognormal",
) -> dict:
    """Recompute oracle fields for a feature matrix (e.g. test split)."""
    logits = zero_rate_scale * (x[:, 0] * 0.8 + x[:, 1] * 0.5)
    p_zero = 1.0 / (1.0 + np.exp(-logits))
    mu = 0.5 + 0.3 * x[:, 2]
    if sigma_x_dependent:
        sigma = np.clip(tail_heaviness + 0.15 * x[:, 3], 0.15, 2.5)
    else:
        sigma = np.full(len(x), tail_heaviness, dtype=np.float32)
    return {
        "p0_oracle": p_zero.astype(np.float32),
        "mu_pos_oracle": mu.astype(np.float32),
        "sigma_pos_oracle": sigma.astype(np.float32),
        "pos_family": pos_family,
        "zero_rate_scale": zero_rate_scale,
        "tail_heaviness": tail_heaviness,
        "sigma_x_dependent": sigma_x_dependent,
    }


def generate_synthetic(
    n_samples: int,
    x_dim: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_samples, x_dim)).astype(np.float32)
    logits = x[:, 0] * 0.8 + x[:, 1] * 0.5
    p_zero = 1.0 / (1.0 + np.exp(-logits))
    is_zero = rng.uniform(size=n_samples) < p_zero
    mu = 0.5 + 0.3 * x[:, 2]
    sigma = 0.4
    y_pos = rng.lognormal(mean=mu, sigma=sigma).astype(np.float32)
    y = np.where(is_zero, 0.0, y_pos).astype(np.float32)
    return x, y


def split_data(
    x: np.ndarray,
    y: np.ndarray,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    splits = {
        "train": idx[:n_train],
        "val": idx[n_train : n_train + n_val],
        "test": idx[n_train + n_val :],
    }
    out = {}
    for name, ind in splits.items():
        out[name] = (x[ind], y[ind])
    return out


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(y).unsqueeze(-1),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def zero_rate(y: np.ndarray) -> float:
    return float((y <= 0).mean())

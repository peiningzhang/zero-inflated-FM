"""Simple precipitation-style benchmark from daily temperature series."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data" / "precip" / "daily-min-temperatures.csv"


def load_precip_arrays(
    csv_path: Path | None = None,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> dict[str, np.ndarray]:
    """
    Features: lagged temps + sin/cos day-of-year.
    Target: zero-inflated 'rainfall' (mm proxy) — 0 on non-decreasing temp days,
    else exponential of downward temp change (semi-continuous, many zeros).
    """
    path = Path(csv_path or DEFAULT_CSV)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")

    df = pd.read_csv(path)
    col = df.columns[1]
    temps = df[col].astype(float).values
    n = len(temps)
    delta = np.diff(temps, prepend=temps[0])
    rainfall = np.where(delta >= 0, 0.0, np.exp(np.minimum(-delta, 10) / 5.0) - 1.0)
    rainfall = np.clip(rainfall, 0, None).astype(np.float32)

    day = np.arange(n) % 365
    x = np.stack(
        [
            temps,
            np.roll(temps, 1),
            np.roll(temps, 7),
            np.sin(2 * np.pi * day / 365),
            np.cos(2 * np.pi * day / 365),
        ],
        axis=1,
    ).astype(np.float32)
    x[0, 1] = temps[0]
    x[:7, 2] = temps[:7]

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
        out[name] = (x[ind], rainfall[ind])
    out["x_dim"] = x.shape[1]
    return out

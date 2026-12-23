"""Unified dataset loading for training scripts."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.fremtpl2 import prepare_fremtpl2_arrays
from src.data.meps import prepare_meps_arrays
from src.data.nmes import prepare_nmes_arrays
from src.data.precip import load_precip_arrays
from src.data.synthetic import generate_synthetic, generate_synthetic_v2, split_data


def load_dataset(cfg: dict) -> dict[str, Any]:
    name = cfg.get("dataset", "synthetic")
    seed = int(cfg.get("seed", 0))

    if name == "synthetic":
        n = int(cfg["n_samples"])
        x_dim = int(cfg["x_dim"])
        sv2 = cfg.get("synthetic_v2")
        if sv2:
            x, y, meta = generate_synthetic_v2(
                n,
                x_dim=x_dim,
                seed=seed,
                zero_rate_scale=float(sv2.get("zero_rate_scale", 1.0)),
                pos_family=str(sv2.get("pos_family", "lognormal")),
                tail_heaviness=float(sv2.get("tail_heaviness", 0.4)),
                sigma_x_dependent=bool(sv2.get("sigma_x_dependent", False)),
            )
            splits = split_data(x, y, seed=seed)
            return {"splits": splits, "x_dim": x_dim, "dataset": name, "synthetic_meta": meta}
        x, y = generate_synthetic(n, x_dim=x_dim, seed=seed)
        splits = split_data(x, y, seed=seed)
        return {"splits": splits, "x_dim": x_dim, "dataset": name}

    if name == "meps":
        data = prepare_meps_arrays(seed=seed, max_samples=cfg.get("max_samples"))
        splits = {k: data[k] for k in ("train", "val", "test")}
        return {"splits": splits, "x_dim": data["x_dim"], "dataset": name}

    if name == "nmes":
        data = prepare_nmes_arrays(
            seed=seed,
            max_samples=cfg.get("max_samples"),
            csv_path=cfg.get("csv_path"),
        )
        splits = {k: data[k] for k in ("train", "val", "test")}
        return {"splits": splits, "x_dim": data["x_dim"], "dataset": name}

    if name == "fremtpl2":
        data = prepare_fremtpl2_arrays(
            seed=seed,
            max_samples=cfg.get("max_samples"),
            parquet_path=cfg.get("parquet_path"),
        )
        splits = {k: data[k] for k in ("train", "val", "test")}
        return {"splits": splits, "x_dim": data["x_dim"], "dataset": name}

    if name == "precip":
        data = load_precip_arrays(seed=seed)
        splits = {k: data[k] for k in ("train", "val", "test")}
        return {"splits": splits, "x_dim": data["x_dim"], "dataset": name}

    raise ValueError(f"Unknown dataset: {name}")

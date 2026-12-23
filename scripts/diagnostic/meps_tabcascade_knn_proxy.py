#!/usr/bin/env python3
"""
DIAGNOSTIC ONLY — TabCascade + KNN proxy for p(Y|X), not a trained conditional model.

Use ZI-TabCascade (`scripts/train_zi_tabcascade.py`) for true conditional p(Y|X).
This script is relocated from `run_meps_tabcascade_exp2.py` for historical KNN numbers.

Protocol:
1) Train/load TabCascade on MEPS joint table.
2) Generate a large synthetic joint pool.
3) Build an approximate conditional sampler Y|X by nearest-neighbor matching on X:
   - for each real test X_i, find neighbors in synthetic X pool
   - sample K Y draws from those neighbors
4) Evaluate with the same multi-sample metrics used by ZIFM.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TAB_ROOT = PROJECT_ROOT / "external" / "tabcascade"
os.chdir(TAB_ROOT)
sys.path.insert(0, str(TAB_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from data.data_preprocess import DataProcessor  # noqa: E402
from model.tabcascade import TabCascade  # noqa: E402
from run_tabcascade_repro import sample_and_postprocess  # noqa: E402
from src.metrics.multi_sample import compute_multisample_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoder", choices=["dt", "gmm"], default="dt")
    p.add_argument("--num-steps", type=int, default=30000)
    p.add_argument("--val-prop", type=float, default=0.1)
    p.add_argument("--test-prop", type=float, default=0.2)
    p.add_argument("--k-values", type=int, nargs="+", default=[50, 100, 200])
    p.add_argument("--pool-multiplier", type=float, default=6.0, help="pool size = multiplier * n_test")
    p.add_argument("--neighbor-candidates", type=int, default=256, help="top-M candidate neighbors per test row")
    p.add_argument("--temperature", type=float, default=0.1, help="distance softmax temperature")
    p.add_argument("--skip-train", action="store_true", help="load checkpoint from out-dir/checkpoint")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "runs/tabcascade/meps_dt")
    return p.parse_args()


def _to_pandas(df: pl.DataFrame):
    return df.to_pandas(use_pyarrow_extension_array=False)


def build_x_embedder(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    # Use training data statistics for both real-test and synthetic-pool transforms.
    return ColumnTransformer(
        [
            ("num", Pipeline([("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )


def conditional_samples_from_pool(
    df_test: pl.DataFrame,
    df_pool: pl.DataFrame,
    target: str,
    cat_cols: list[str],
    num_cols: list[str],
    k_values: list[int],
    m_candidates: int,
    temperature: float,
    seed: int,
) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_cols = [c for c in (cat_cols + num_cols) if c != target]

    test_pd = _to_pandas(df_test.select(x_cols + [target]))
    pool_pd = _to_pandas(df_pool.select(x_cols + [target]))

    embedder = build_x_embedder(
        cat_cols=[c for c in cat_cols if c != target],
        num_cols=[c for c in num_cols if c != target],
    )
    x_pool = embedder.fit_transform(pool_pd[x_cols])
    x_test = embedder.transform(test_pd[x_cols])

    max_k = max(k_values)
    m_eff = max(max_k, min(m_candidates, len(pool_pd)))
    nn = NearestNeighbors(n_neighbors=m_eff, metric="euclidean")
    nn.fit(x_pool)
    dists, inds = nn.kneighbors(x_test, return_distance=True)

    y_pool = pool_pd[target].to_numpy(dtype=float)
    y_true = test_pd[target].to_numpy(dtype=float)
    y_true = np.clip(y_true, 0, None)

    # Probabilities across nearest neighbors; lower distance gets higher weight.
    if temperature <= 0:
        temperature = 0.1
    scaled = -dists / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)

    out: dict[int, np.ndarray] = {}
    for k in k_values:
        y_s = np.zeros((len(test_pd), k), dtype=float)
        for i in range(len(test_pd)):
            choose_local = rng.choice(m_eff, size=k, replace=True, p=probs[i])
            choose_global = inds[i, choose_local]
            y_s[i, :] = y_pool[choose_global]
        out[k] = np.clip(y_s, 0, None)
    return y_true, out


def main() -> None:
    args = parse_args()
    out_dir_arg = Path(args.out_dir)
    out_dir = (PROJECT_ROOT / out_dir_arg).resolve() if not out_dir_arg.is_absolute() else out_dir_arg.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint"

    t0 = time.perf_counter()
    dp = DataProcessor(
        "meps",
        None,
        args.seed,
        val_prop=args.val_prop,
        test_prop=args.test_prop,
        missing_mechanism=None,
    )
    dp.get_data_loaders(mean_impute=False)
    df_trn, df_val, df_test = dp.get_data_splits()
    train_loader, _ = dp.get_data_loaders(mean_impute=False)
    x_cat_trn = train_loader.data[0][:, : len(dp.cat_cols)]
    x_num_trn = train_loader.data[1]
    prep_sec = time.perf_counter() - t0

    config = OmegaConf.load("model/config.yaml")
    config.data.encoder = args.encoder
    config.lowres.training.num_steps_train = args.num_steps
    OmegaConf.save(config, out_dir / "config_exp2_used.yaml")

    t1 = time.perf_counter()
    if args.skip_train:
        tc = TabCascade(config, args.seed)
        tc.load_model(ckpt_dir)
        train_sec = 0.0
    else:
        tc = TabCascade(config, args.seed)
        tc.train(x_cat_trn, x_num_trn)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tc.save_model(ckpt_dir)
        train_sec = time.perf_counter() - t1

    n_test = df_test.height
    pool_n = int(max(20000, round(args.pool_multiplier * n_test)))
    t2 = time.perf_counter()
    df_pool = sample_and_postprocess(tc, dp, pool_n, df_trn)
    df_pool.write_parquet(out_dir / "exp2_joint_pool.parquet")
    pool_sec = time.perf_counter() - t2

    t3 = time.perf_counter()
    y_true, by_k_samples = conditional_samples_from_pool(
        df_test=df_test,
        df_pool=df_pool,
        target=dp.target,
        cat_cols=dp.cat_cols,
        num_cols=dp.num_cols,
        k_values=args.k_values,
        m_candidates=args.neighbor_candidates,
        temperature=args.temperature,
        seed=args.seed,
    )

    results = {
        "experiment": "meps_exp2_conditional_y_given_x",
        "method": "tabcascade_knn_conditional",
        "dataset": "meps",
        "target": dp.target,
        "encoder": args.encoder,
        "num_steps_train": int(args.num_steps),
        "n_train": int(df_trn.height),
        "n_val": int(df_val.height),
        "n_test": int(df_test.height),
        "pool_n": int(pool_n),
        "neighbor_candidates": int(args.neighbor_candidates),
        "temperature": float(args.temperature),
        "by_k": {},
    }

    for k in args.k_values:
        m = compute_multisample_metrics(y_true, by_k_samples[k], gate_p0=None)
        results["by_k"][str(k)] = m
    eval_sec = time.perf_counter() - t3

    results["runtime_sec"] = {
        "preprocess": prep_sec,
        "train": train_sec,
        "pool_generate": pool_sec,
        "conditional_eval": eval_sec,
        "total": prep_sec + train_sec + pool_sec + eval_sec,
    }
    results["notes"] = {
        "protocol": "Approximate Y|X via nearest-neighbor resampling from a TabCascade synthetic joint pool",
        "fairness": "Evaluated with the same compute_multisample_metrics as ZIFM",
    }

    out_json = out_dir / "exp2_conditional_metrics.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

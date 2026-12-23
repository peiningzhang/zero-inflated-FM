#!/usr/bin/env python3
"""
Experiment 3: Zero-aware cascade ablation on top of TabCascade conditional protocol.

Compares:
1) vanilla TabCascade-conditional (same as Exp2 KNN resampling from synthetic joint pool)
2) zero-aware cascade:
   - fit p0(X) gate on real train split
   - sample zero/nonzero by gate
   - if nonzero, sample Y from positive neighbors only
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
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TAB_ROOT = Path(__file__).resolve().parents[1] / "external" / "tabcascade"
PROJECT_ROOT = TAB_ROOT.parents[1]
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
    p.add_argument("--pool-multiplier", type=float, default=6.0)
    p.add_argument("--neighbor-candidates", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "runs/tabcascade/meps_dt")
    return p.parse_args()


def _to_pandas(df: pl.DataFrame):
    return df.to_pandas(use_pyarrow_extension_array=False)


def build_x_embedder(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", Pipeline([("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )


def _softmax_probs(dists: np.ndarray, temperature: float) -> np.ndarray:
    t = max(temperature, 1e-4)
    s = -dists / t
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=1, keepdims=True)
    return p


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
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
    OmegaConf.save(config, out_dir / "config_exp3_used.yaml")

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
    df_pool.write_parquet(out_dir / "exp3_joint_pool.parquet")
    pool_sec = time.perf_counter() - t2

    target = dp.target
    x_cols = [c for c in (dp.cat_cols + dp.num_cols) if c != target]
    trn_pd = _to_pandas(df_trn.select(x_cols + [target]))
    test_pd = _to_pandas(df_test.select(x_cols + [target]))
    pool_pd = _to_pandas(df_pool.select(x_cols + [target]))

    embedder = build_x_embedder(
        cat_cols=[c for c in dp.cat_cols if c != target],
        num_cols=[c for c in dp.num_cols if c != target],
    )
    x_train = embedder.fit_transform(trn_pd[x_cols])
    x_test = embedder.transform(test_pd[x_cols])
    x_pool = embedder.transform(pool_pd[x_cols])

    y_true = np.clip(test_pd[target].to_numpy(dtype=float), 0, None)
    y_pool = np.clip(pool_pd[target].to_numpy(dtype=float), 0, None)

    max_k = max(args.k_values)
    m_eff = max(max_k, min(args.neighbor_candidates, len(pool_pd)))
    nn = NearestNeighbors(n_neighbors=m_eff, metric="euclidean")
    nn.fit(x_pool)
    dists, inds = nn.kneighbors(x_test, return_distance=True)
    probs = _softmax_probs(dists, args.temperature)

    # Zero gate fitted on real train (ablation branch).
    z_train = (trn_pd[target].to_numpy(dtype=float) <= 0).astype(int)
    gate = LogisticRegression(max_iter=1000, solver="lbfgs")
    gate.fit(x_train, z_train)
    p0_gate = gate.predict_proba(x_test)[:, 1]

    by_method: dict[str, dict[str, dict[str, float]]] = {
        "vanilla": {},
        "zero_aware": {},
    }

    t3 = time.perf_counter()
    for k in args.k_values:
        s_vanilla = np.zeros((len(test_pd), k), dtype=float)
        s_zi = np.zeros((len(test_pd), k), dtype=float)
        for i in range(len(test_pd)):
            local_idx = np.arange(m_eff)
            global_idx = inds[i]
            local_p = probs[i]

            choose_local_v = rng.choice(local_idx, size=k, replace=True, p=local_p)
            choose_global_v = global_idx[choose_local_v]
            s_vanilla[i, :] = y_pool[choose_global_v]

            pos_mask = y_pool[global_idx] > 0
            if pos_mask.any():
                pos_local = local_idx[pos_mask]
                pos_probs = local_p[pos_mask]
                pos_probs = pos_probs / pos_probs.sum()
            else:
                pos_local = local_idx
                pos_probs = local_p

            z_draw = rng.random(k) < p0_gate[i]
            n_pos = int((~z_draw).sum())
            s_zi[i, z_draw] = 0.0
            if n_pos > 0:
                choose_local_p = rng.choice(pos_local, size=n_pos, replace=True, p=pos_probs)
                choose_global_p = global_idx[choose_local_p]
                s_zi[i, ~z_draw] = y_pool[choose_global_p]

        by_method["vanilla"][str(k)] = compute_multisample_metrics(y_true, np.clip(s_vanilla, 0, None), gate_p0=None)
        by_method["zero_aware"][str(k)] = compute_multisample_metrics(
            y_true, np.clip(s_zi, 0, None), gate_p0=p0_gate
        )

    eval_sec = time.perf_counter() - t3

    result = {
        "experiment": "meps_exp3_zero_aware_cascade_ablation",
        "dataset": "meps",
        "target": target,
        "encoder": args.encoder,
        "num_steps_train": int(args.num_steps),
        "n_train": int(df_trn.height),
        "n_val": int(df_val.height),
        "n_test": int(df_test.height),
        "pool_n": int(pool_n),
        "neighbor_candidates": int(args.neighbor_candidates),
        "temperature": float(args.temperature),
        "gate_model": "logistic_regression_on_real_train",
        "by_method": by_method,
        "runtime_sec": {
            "preprocess": prep_sec,
            "train": train_sec,
            "pool_generate": pool_sec,
            "ablation_eval": eval_sec,
            "total": prep_sec + train_sec + pool_sec + eval_sec,
        },
    }

    out_json = out_dir / "exp3_ablation_metrics.json"
    out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Experiment 1: TabCascade on MEPS full-table (unconditional joint generation).

Train TabCascade (DT encoder), generate n_train synthetic rows, evaluate TOTEXP22:
  - zero mass error
  - positive Wasserstein
  - tail quantile error
  - correlation structure vs real train
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TAB_ROOT = Path(__file__).resolve().parents[1] / "external" / "tabcascade"
PROJECT_ROOT = TAB_ROOT.parents[1]
os.chdir(TAB_ROOT)
sys.path.insert(0, str(TAB_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf  # noqa: E402

import polars as pl  # noqa: E402

from data.data_preprocess import DataProcessor  # noqa: E402
from evaluation.eval_similarity import SimilarityScores  # noqa: E402
from model.tabcascade import TabCascade  # noqa: E402

from run_tabcascade_repro import align_generated_dtypes, sample_and_postprocess  # noqa: E402
from src.metrics.evaluate import compute_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-steps", type=int, default=30000)
    p.add_argument("--encoder", default="dt", choices=["dt", "gmm"])
    p.add_argument("--val-prop", type=float, default=0.1)
    p.add_argument("--test-prop", type=float, default=0.2)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "runs/tabcascade/meps_dt")
    p.add_argument("--smoke", action="store_true", help="500 steps for quick test")
    p.add_argument("--skip-train", action="store_true", help="Load checkpoint from out-dir")
    return p.parse_args()


def eval_totexp22(y_true: np.ndarray, y_gen: np.ndarray) -> dict[str, float]:
    """Marginal generative metrics on TOTEXP22 (diagnostic for Exp1)."""
    x_dummy = np.zeros((len(y_true), 4))
    m = compute_metrics(y_true, y_gen, x_dummy, sample_time=0.0, nfe=0)
    return {
        "zero_mass_error": m["zero_mass_error"],
        "subgroup_zero_mass_error": m["subgroup_zero_mass_error"],
        "positive_wasserstein": m["positive_wasserstein"],
        "tail_quantile_error": m["tail_quantile_error"],
        "p0_true": m["p0_true"],
        "p0_pred": m["p0_pred"],
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        args.num_steps = 500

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
    prep_sec = time.perf_counter() - t0

    train_loader, _ = dp.get_data_loaders(mean_impute=False)
    x_cat_trn = train_loader.data[0][:, : len(dp.cat_cols)]
    x_num_trn = train_loader.data[1]
    n_train = x_num_trn.shape[0]

    config = OmegaConf.load("model/config.yaml")
    config.data.encoder = args.encoder
    config.lowres.training.num_steps_train = args.num_steps
    OmegaConf.save(config, out_dir / "config_used.yaml")

    ckpt_dir = out_dir / "checkpoint"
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

    t2 = time.perf_counter()
    df_gen = sample_and_postprocess(tc, dp, n_train, df_trn)
    df_gen.write_parquet(out_dir / "df_gen_train.parquet")
    gen_sec = time.perf_counter() - t2

    target = dp.target
    y_trn = df_trn[target].to_numpy().astype(float)
    y_gen = df_gen[target].to_numpy().astype(float)
    y_gen = np.clip(y_gen, 0, None)

    t3 = time.perf_counter()
    totexp_metrics = eval_totexp22(y_trn, y_gen)
    sim = SimilarityScores(df_trn, df_test, dp.cat_cols)
    corr_gen = sim.compute_diff_in_corr(df_gen)
    corr_test = sim.corr_test_diffs
    eval_sec = time.perf_counter() - t3

    result = {
        "experiment": "meps_exp1_full_table",
        "dataset": "meps",
        "encoder": args.encoder,
        "num_steps_train": int(args.num_steps),
        "n_rows_total": int(df_trn.height + df_val.height + df_test.height),
        "n_train": int(n_train),
        "n_val": int(df_val.height),
        "n_test": int(df_test.height),
        "target": target,
        "totexp22": totexp_metrics,
        "correlation_vs_train": {
            "l2_norm_diff": corr_gen["corr_l2_norm_diff"],
            "avg_abs_diff": corr_gen["corr_avg_abs_diff"],
            "max_abs_diff": corr_gen["corr_max_abs_diff"],
        },
        "correlation_train_vs_test_reference": {
            "l2_norm_diff": corr_test["corr_l2_norm_diff"],
            "avg_abs_diff": corr_test["corr_avg_abs_diff"],
        },
        "similarity_marginals": sim.compute_similarity(df_trn, df_gen),
        "runtime_sec": {
            "preprocess": prep_sec,
            "train": train_sec,
            "generate": gen_sec,
            "eval": eval_sec,
            "total": prep_sec + train_sec + gen_sec + eval_sec,
        },
        "notes": {
            "purpose": "Exp1 diagnostic: unconditional joint generation; TOTEXP22 marginals + correlation",
            "gating": "Does not decide backbone alone; see AGENT_NOTES MEPS gating tree",
        },
    }

    out_path = out_dir / "exp1_full_table.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

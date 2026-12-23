#!/usr/bin/env python3
"""Train TabCascade (or load checkpoint), generate, and compute all official eval metrics."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TAB_ROOT = Path(__file__).resolve().parents[1] / "external" / "tabcascade"
os.chdir(TAB_ROOT)
sys.path.insert(0, str(TAB_ROOT))

from omegaconf import OmegaConf  # noqa: E402

import polars as pl  # noqa: E402

from data.data_preprocess import DataProcessor  # noqa: E402
from evaluation.eval_alphaprecision import AlphaPrecision  # noqa: E402
from evaluation.eval_dcr import DCRScore  # noqa: E402
from evaluation.eval_detection import DetectionScore  # noqa: E402
from evaluation.eval_mia import MIAScore  # noqa: E402
from evaluation.eval_ml_efficiency import MLEScore  # noqa: E402
from evaluation.eval_similarity import SimilarityScores  # noqa: E402
from model.tabcascade import TabCascade  # noqa: E402

# Reuse helpers from repro script
PROJECT_ROOT = TAB_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_tabcascade_repro import align_generated_dtypes, sample_and_postprocess  # noqa: E402


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in (
                "dcr_raw",
                "corr_abs_diff",
                "mle_feat_imp_real",
                "mle_feat_imp_gen",
                "detection_feat_imp",
            ):
                continue
            out[k] = to_jsonable(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, pl.DataFrame):
        return obj.to_dicts()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except (ValueError, TypeError):
            return str(obj)
    return str(obj)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoder", default="dt", choices=["dt", "gmm"])
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--missing-mechanism", default="none", choices=["none", "mnar", "mcar", "mar"])
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Load model; skip training if set")
    p.add_argument("--skip-train", action="store_true", help="Load checkpoint from out-dir/checkpoint")
    p.add_argument(
        "--metrics-only",
        action="store_true",
        help="Skip train/sample; use existing checkpoint + df_gen.parquet in out-dir",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    missing = None if args.missing_mechanism == "none" else args.missing_mechanism
    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (PROJECT_ROOT / out_dir).resolve()
    else:
        out_dir = (PROJECT_ROOT / "runs" / "tabcascade" / f"{args.dataset}_dt").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    data_processor = DataProcessor(
        args.dataset,
        None,
        args.seed,
        val_prop=0.1,
        test_prop=0.2,
        cat_min_freq=5,
        missing_mechanism=missing,
        seed_missings=args.seed,
    )
    timings["preprocess"] = time.perf_counter() - t0

    train_loader, _ = data_processor.get_data_loaders(mean_impute=False)
    x_cat_trn = train_loader.data[0]
    x_num_trn = train_loader.data[1]
    x_cat_trn = x_cat_trn[:, : len(data_processor.cat_cols)]
    n_samples = x_num_trn.shape[0]

    config = OmegaConf.load("model/config.yaml")
    if args.num_steps is not None:
        config.lowres.training.num_steps_train = args.num_steps
    config.data.encoder = args.encoder
    OmegaConf.save(config, out_dir / "config_used.yaml")

    df_trn, df_val, df_test = data_processor.get_data_splits()

    tabcascade = None
    if args.metrics_only:
        gen_path = out_dir / "df_gen.parquet"
        if not gen_path.exists():
            raise FileNotFoundError(f"--metrics-only requires {gen_path}")
        df_gen = pl.read_parquet(gen_path)
        df_gen = align_generated_dtypes(df_trn, df_gen)
        ckpt_dir = args.checkpoint_dir or (out_dir / "checkpoint")
        config = OmegaConf.load(out_dir / "config_used.yaml")
        tabcascade = TabCascade(config, args.seed)
        tabcascade.load_model(ckpt_dir)
        timings["train"] = 0.0
        timings["sample"] = 0.0
        # encoders already fit via get_data_loaders above
    else:
        ckpt_dir = args.checkpoint_dir or (out_dir / "checkpoint")
        t1 = time.perf_counter()
        if args.skip_train or args.checkpoint_dir:
            tabcascade = TabCascade(config, args.seed)
            tabcascade.load_model(ckpt_dir)
            timings["train"] = 0.0
        else:
            tabcascade = TabCascade(config, args.seed)
            tabcascade.train(x_cat_trn, x_num_trn)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            tabcascade.save_model(ckpt_dir)
            timings["train"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        df_gen = sample_and_postprocess(tabcascade, data_processor, n_samples, df_trn)
        df_gen.write_parquet(out_dir / "df_gen.parquet")
        timings["sample"] = time.perf_counter() - t2

    n_test = df_test.height
    t2b = time.perf_counter()
    if tabcascade is None:
        ckpt_dir = args.checkpoint_dir or (out_dir / "checkpoint")
        tabcascade = TabCascade(config, args.seed)
        tabcascade.load_model(ckpt_dir)
    df_gen_test = sample_and_postprocess(tabcascade, data_processor, n_test, df_trn)
    df_gen_test.write_parquet(out_dir / "df_gen_test.parquet")
    timings["sample_test"] = time.perf_counter() - t2b

    # Columns for eval (target may be in num_cols for regression)
    cat_cols = list(data_processor.cat_cols)
    num_cols = list(data_processor.num_cols)
    target = data_processor.target

    metrics: dict[str, Any] = {}

    t3 = time.perf_counter()
    det = DetectionScore(cat_cols, num_cols)
    det_test = det.estimate_score(df_test, df_gen_test, seed=args.seed, nfold=5)
    det_train = det.estimate_score(df_trn, df_gen, seed=args.seed, nfold=5)
    metrics["detection"] = {
        "detection_score": det_test["detection_score"],
        "split": "test",
        "detection_score_train": det_train["detection_score"],
        "split_train_note": "official toy_example uses train split; reported for comparison only",
    }
    timings["detection"] = time.perf_counter() - t3

    t4 = time.perf_counter()
    mle = MLEScore(cat_cols, num_cols, target)
    metrics["ml_efficiency"] = mle.get_score(df_trn, df_test, df_gen, args.seed)
    timings["ml_efficiency"] = time.perf_counter() - t4

    t5 = time.perf_counter()
    sim = SimilarityScores(df_trn, df_test, cat_cols)
    metrics["similarity"] = {
        "train_vs_test": sim.sim_test,
        "train_vs_gen": sim.compute_similarity(df_trn, df_gen),
        "corr_train_vs_gen": sim.compute_diff_in_corr(df_gen),
        "sdmetrics": sim.compute_colwise_density_metrics(df_trn, df_gen),
    }
    timings["similarity"] = time.perf_counter() - t5

    t6 = time.perf_counter()
    dcr = DCRScore(df_trn, df_test, cat_cols, num_cols)
    metrics["dcr"] = dcr.compute_dcr(df_gen, seed=args.seed)
    timings["dcr"] = time.perf_counter() - t6

    t7 = time.perf_counter()
    ap = AlphaPrecision(cat_cols)
    metrics["alpha_precision"] = ap.estimate_scores(df_trn, df_gen, seed=args.seed)
    timings["alpha_precision"] = time.perf_counter() - t7

    t8 = time.perf_counter()
    mia = MIAScore(cat_cols, num_cols)
    metrics["mia"] = mia.estimate_score(df_trn, df_test, df_gen, seed=args.seed)
    timings["mia"] = time.perf_counter() - t8

    timings["total"] = time.perf_counter() - t0

    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "encoder": args.encoder,
        "missing_mechanism": missing,
        "n_train": n_samples,
        "n_val": df_val.height,
        "n_test": df_test.height,
        "task": data_processor.task,
        "target": target,
        "metrics": to_jsonable(metrics),
        "runtime_sec": timings,
        "detection_split": "test",
        "notes": {
            "detection": "TEST real vs synthetic (n_test rows each, 5-fold LGBM CV); higher=better",
            "ml_efficiency": "LGBM on real vs synthetic, evaluated on held-out TEST; lower mle_abs_diff=better",
            "similarity": "JD/WD/corr/SDMetrics; train vs gen",
            "dcr": "distance to closest record; dcr_share~0.5 is ideal privacy/utility tradeoff",
            "alpha_precision": "higher=better",
            "mia": "membership inference; higher=better privacy (harder to infer membership)",
        },
    }

    out_json = out_dir / "metrics_full.json"
    out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

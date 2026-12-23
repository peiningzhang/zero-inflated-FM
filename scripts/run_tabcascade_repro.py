#!/usr/bin/env python3
"""Train TabCascade on an official dataset and report detection score + runtime."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# TabCascade expects CWD = repo root (data/, model/, evaluation/).
TAB_ROOT = Path(__file__).resolve().parents[1] / "external" / "tabcascade"
os.chdir(TAB_ROOT)
sys.path.insert(0, str(TAB_ROOT))

from omegaconf import OmegaConf  # noqa: E402

import polars as pl  # noqa: E402

from data.data_preprocess import DataProcessor  # noqa: E402
from evaluation.eval_detection import DetectionScore  # noqa: E402
from model.tabcascade import TabCascade  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, help="Dataset name (e.g. nmes, credit_g, phoneme, adult)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-steps", type=int, default=None, help="Override lowres.training.num_steps_train")
    p.add_argument(
        "--missing-mechanism",
        default="none",
        choices=["none", "mnar", "mcar", "mar"],
        help="Simulated missingness for numerical features (toy example uses mnar on adult)",
    )
    p.add_argument("--val-prop", type=float, default=0.1)
    p.add_argument("--test-prop", type=float, default=0.2)
    p.add_argument("--encoder", default=None, choices=["dt", "gmm"], help="Override config data.encoder")
    p.add_argument("--out-dir", type=Path, default=None, help="Defaults to ../../runs/tabcascade/<dataset>")
    p.add_argument("--save-model", action="store_true", help="Save checkpoint under out-dir/checkpoint")
    return p.parse_args()


def sample_and_postprocess(
    tabcascade: TabCascade,
    data_processor: DataProcessor,
    n_samples: int,
    dtype_ref: pl.DataFrame,
) -> pl.DataFrame:
    x_cat_gen, x_num_gen = tabcascade.sample(n_samples)
    df_gen = data_processor.postprocess(x_cat_gen, x_num_gen, includes_miss_ind=False)
    return align_generated_dtypes(dtype_ref, df_gen)


def align_generated_dtypes(df_ref: pl.DataFrame, df_gen: pl.DataFrame) -> pl.DataFrame:
    """Match reference dtypes so detection eval can vstack (int cols stay int)."""
    casts = []
    for col, dtype in df_ref.schema.items():
        if col in df_gen.columns and df_gen.schema[col] != dtype:
            if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
                casts.append(pl.col(col).round().cast(dtype))
            else:
                casts.append(pl.col(col).cast(dtype))
    if casts:
        df_gen = df_gen.with_columns(casts)
    return df_gen


def main() -> None:
    args = parse_args()
    missing = None if args.missing_mechanism == "none" else args.missing_mechanism

    project_root = TAB_ROOT.parents[1]
    out_dir = args.out_dir or (project_root / "runs" / "tabcascade" / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    data_processor = DataProcessor(
        args.dataset,
        None,
        args.seed,
        val_prop=args.val_prop,
        test_prop=args.test_prop,
        cat_min_freq=5,
        missing_mechanism=missing,
        seed_missings=args.seed,
        p_miss=0.1,
        p_obs=0.3,
    )
    prep_sec = time.perf_counter() - t0

    train_loader, _ = data_processor.get_data_loaders(mean_impute=False)
    x_cat_trn = train_loader.data[0]
    x_num_trn = train_loader.data[1]
    x_cat_trn = x_cat_trn[:, : len(data_processor.cat_cols)]

    config = OmegaConf.load("model/config.yaml")
    if args.num_steps is not None:
        config.lowres.training.num_steps_train = args.num_steps
    if args.encoder is not None:
        config.data.encoder = args.encoder

    config_path = out_dir / "config_used.yaml"
    OmegaConf.save(config, config_path)

    t1 = time.perf_counter()
    tabcascade = TabCascade(config, args.seed)
    tabcascade.train(x_cat_trn, x_num_trn)
    train_sec = time.perf_counter() - t1

    if args.save_model:
        ckpt_dir = out_dir / "checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tabcascade.save_model(ckpt_dir)

    df_trn, _, df_test = data_processor.get_data_splits()
    n_train = x_num_trn.shape[0]
    n_test = df_test.height

    t2 = time.perf_counter()
    df_gen_test = sample_and_postprocess(tabcascade, data_processor, n_test, df_trn)
    sample_sec = time.perf_counter() - t2

    t3 = time.perf_counter()
    detect = DetectionScore(data_processor.cat_cols, data_processor.num_cols)
    det = detect.estimate_score(df_test, df_gen_test, seed=args.seed, nfold=5)
    eval_sec = time.perf_counter() - t3

    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_mechanism": missing,
        "encoder": config.data.encoder,
        "num_steps_train": int(config.lowres.training.num_steps_train),
        "detection_split": "test",
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_cat_cols": len(data_processor.cat_cols),
        "n_num_cols": len(data_processor.num_cols),
        "task": data_processor.task,
        "detection_score": float(det["detection_score"]),
        "detection_std": float(det.get("detection_std", 0.0)),
        "runtime_sec": {
            "preprocess": prep_sec,
            "train": train_sec,
            "sample": sample_sec,
            "eval_detection": eval_sec,
            "total": prep_sec + train_sec + sample_sec + eval_sec,
        },
        "config_path": str(config_path),
        "tabcascade_root": str(TAB_ROOT),
    }
    out_json = out_dir / "metrics.json"
    out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

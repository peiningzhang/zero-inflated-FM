#!/usr/bin/env python3
"""Recompute detection on TEST split only (load checkpoint, sample n_test, evaluate)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TAB_ROOT = Path(__file__).resolve().parents[1] / "external" / "tabcascade"
os.chdir(TAB_ROOT)
sys.path.insert(0, str(TAB_ROOT))

from omegaconf import OmegaConf  # noqa: E402

from data.data_preprocess import DataProcessor  # noqa: E402
from evaluation.eval_detection import DetectionScore  # noqa: E402
from model.tabcascade import TabCascade  # noqa: E402

PROJECT_ROOT = TAB_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_tabcascade_repro import sample_and_postprocess  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nmes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "runs/tabcascade/nmes_dt")
    p.add_argument("--missing-mechanism", default="none")
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    missing = None if args.missing_mechanism == "none" else args.missing_mechanism

    dp = DataProcessor(
        args.dataset,
        None,
        args.seed,
        val_prop=0.1,
        test_prop=0.2,
        missing_mechanism=missing,
        seed_missings=args.seed,
    )
    dp.get_data_loaders(mean_impute=False)  # required for postprocess encoders
    df_trn, _, df_test = dp.get_data_splits()

    config = OmegaConf.load(out_dir / "config_used.yaml")
    tc = TabCascade(config, args.seed)
    tc.load_model(out_dir / "checkpoint")

    t0 = time.perf_counter()
    df_gen_test = sample_and_postprocess(tc, dp, df_test.height, df_trn)
    sample_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    det = DetectionScore(dp.cat_cols, dp.num_cols)
    res_test = det.estimate_score(df_test, df_gen_test, seed=args.seed, nfold=5)
    res_train = det.estimate_score(df_trn, sample_and_postprocess(tc, dp, df_trn.height, df_trn), seed=args.seed, nfold=5)
    eval_sec = time.perf_counter() - t1

    out = {
        "dataset": args.dataset,
        "detection_split": "test",
        "detection_score": res_test["detection_score"],
        "detection_score_train_toy_example": res_train["detection_score"],
        "n_test": df_test.height,
        "n_train": df_trn.height,
        "runtime_sec": {"sample_test": sample_sec, "eval": eval_sec},
    }
    path = out_dir / "detection_test.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Eval-only K × steps sweep for cond_residual checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.metrics.branch_metrics import eval_branch_metrics
from src.zifm.cond_residual import load_cond_residual_ckpt, sample_cond_residual_multi
from src.zifm.gate_calibration import GateCalibration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/branches/cond_residual_meps.yaml"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/branches/cond_residual_meps"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--k-values", type=int, nargs="+", default=[200, 500, 1000])
    parser.add_argument("--sample-steps", type=int, nargs="+", default=[40, 50, 60])
    parser.add_argument("--r-tail-scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_dir = ROOT / args.run_dir
    ckpt = args.checkpoint or (run_dir / "checkpoint.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    y_test, x_test = loaded["splits"]["test"][1], loaded["splits"]["test"][0]

    hidden = int(cfg.get("hidden", 256))
    gate, velocity, moment, meta = load_cond_residual_ckpt(ckpt, device, hidden)
    scale = float(meta.get("tail_scale", cfg.get("tail_scale", 2.0)))
    r_tail_scale = float(args.r_tail_scale or meta.get("inference_r_tail_scale", 1.0))
    cal = GateCalibration.load(run_dir / "gate_calibration.json")

    x_t = torch.from_numpy(x_test).to(device)
    grid = {}
    for steps in args.sample_steps:
        for k in args.k_values:
            t0 = time.perf_counter()
            samples, p0 = sample_cond_residual_multi(
                gate, velocity, moment, x_t, k, steps, scale, cal, r_tail_scale=r_tail_scale
            )
            m = eval_branch_metrics(y_test, samples, p0)
            m["sec"] = time.perf_counter() - t0
            m["sample_steps"] = steps
            m["r_tail_scale"] = r_tail_scale
            key = f"K{k}_steps{steps}"
            grid[key] = m
            print(
                f"{key} r_scale={r_tail_scale}: RMSE={m['mean_rmse']:.0f} MAE={m['mean_mae']:.0f} "
                f"zero={m['zero_mass_error_pooled']:.4f} posW={m['positive_wasserstein']:.1f} "
                f"tail={m['positive_tail_quantile_error']:.1f}"
            )

    out = args.out or (run_dir / "sweep_k_steps.json")
    out.write_text(
        json.dumps(
            {"checkpoint": str(ckpt), "r_tail_scale": r_tail_scale, "grid": grid},
            indent=2,
            default=float,
        )
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

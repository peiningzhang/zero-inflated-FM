#!/usr/bin/env python3
"""K and ODE step (NFE) sweep for logstd ZIFM on MEPS test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.eval_meps_multisample import load_models
from src.data.loaders import load_dataset
from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.positive_transform import load_log_transform
from src.zifm.target_refinement import TargetRefinement, apply_target_refinement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/meps_zifm_logstd.yaml"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/meps_zifm_logstd"))
    parser.add_argument("--k-values", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
    parser.add_argument("--sample-steps", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--target-refinement", type=Path, default=None)
    parser.add_argument("--use-calibration", action="store_true", default=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_dir = ROOT / args.run_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    x_test, y_test = loaded["splits"]["test"]
    x_t = torch.from_numpy(x_test).to(device)

    gate, velocity, ckpt_meta = load_models(cfg, run_dir, device)
    log_transform = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=ckpt_meta)
    refinement = TargetRefinement(method="none")
    if args.target_refinement:
        refinement = TargetRefinement.load(args.target_refinement)
    cal = GateCalibration.load(run_dir / "gate_calibration.json") if args.use_calibration else None

    grid = {}
    for steps in args.sample_steps:
        for k in args.k_values:
            samples, p0 = sample_zifm_multi(
                gate, velocity, x_t, k=k, steps=steps,
                log_positive=True,
                tail_scale=float(cfg.get("tail_scale", 2.0)),
                log_transform=log_transform,
                calibration=cal,
            )
            if refinement.method != "none" and log_transform is not None:
                samples = apply_target_refinement(samples, log_transform, refinement)
            m = compute_multisample_metrics(y_test, samples, gate_p0=p0)
            key = f"K{k}_steps{steps}"
            grid[key] = {
                "K": k,
                "sample_steps": steps,
                "mean_rmse": m["mean_rmse"],
                "mean_mae": m["mean_mae"],
                "zero_mass_error_pooled": m["zero_mass_error_pooled"],
                "positive_wasserstein": m["positive_wasserstein"],
                "positive_tail_quantile_error": m["positive_tail_quantile_error"],
            }
            print(
                f"{key}: RMSE={m['mean_rmse']:.0f} MAE={m['mean_mae']:.0f} "
                f"zero={m['zero_mass_error_pooled']:.4f} posW={m['positive_wasserstein']:.1f} "
                f"tail={m['positive_tail_quantile_error']:.1f}"
            )

    out = args.out or (run_dir / "refinement" / "k_nfe_sweep.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"grid": grid, "refinement": refinement.to_dict()}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

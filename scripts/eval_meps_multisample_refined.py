#!/usr/bin/env python3
"""Eval ZIFM multisample on test with optional target-space refinement."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_meps_multisample import load_models
from src.data.loaders import load_dataset
from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.positive_transform import load_log_transform
from src.zifm.target_refinement import TargetRefinement, apply_target_refinement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--k-values", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--use-calibration", action="store_true")
    parser.add_argument("--target-refinement", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    x_test, y_test = loaded["splits"]["test"]
    x_t = torch.from_numpy(x_test).to(device)

    gate, velocity, ckpt_meta = load_models(cfg, run_dir, device)
    steps = args.sample_steps or int(cfg.get("sample_steps", 50))
    log_transform = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=ckpt_meta)

    refinement = TargetRefinement(method="none")
    if args.target_refinement is not None:
        refinement = TargetRefinement.load(args.target_refinement)

    calibration = None
    if args.use_calibration:
        cal_path = run_dir / "gate_calibration.json"
        calibration = GateCalibration.load(cal_path)

    results = {
        "run_dir": str(run_dir),
        "sample_steps": steps,
        "target_refinement": refinement.to_dict(),
        "use_calibration": args.use_calibration,
        "by_k": {},
    }

    for k in args.k_values:
        t0 = time.perf_counter()
        samples, p0 = sample_zifm_multi(
            gate, velocity, x_t, k=k, steps=steps,
            log_positive=bool(cfg.get("log_positive", False)),
            tail_scale=float(cfg.get("tail_scale", 2.0)),
            log_transform=log_transform,
            calibration=calibration,
        )
        if log_transform is not None and refinement.method != "none":
            samples = apply_target_refinement(samples, log_transform, refinement)
        elapsed = time.perf_counter() - t0
        metrics = compute_multisample_metrics(y_test, samples, gate_p0=p0)
        metrics["total_sampling_sec"] = elapsed
        block = dict(metrics)
        results["by_k"][str(k)] = block
        print(
            f"K={k} steps={steps} ref={refinement.method}: "
            f"RMSE={metrics['mean_rmse']:.1f} MAE={metrics['mean_mae']:.1f} "
            f"zero={metrics['zero_mass_error_pooled']:.4f} "
            f"posW={metrics['positive_wasserstein']:.1f} "
            f"tail={metrics['positive_tail_quantile_error']:.1f}"
        )

    out = args.out or (
        run_dir / "refinement" / f"test_{refinement.method}_steps{steps}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

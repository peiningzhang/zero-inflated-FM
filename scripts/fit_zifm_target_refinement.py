#!/usr/bin/env python3
"""Fit SDPM-style target-space refinements on MEPS val multisamples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform
from src.zifm.target_refinement import (
    TargetRefinement,
    apply_target_refinement,
    fit_affine,
    fit_piecewise_affine,
    fit_quantile_match,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/meps_zifm_logstd.yaml"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/meps_zifm_logstd"))
    parser.add_argument("--k-tune", type=int, default=50)
    parser.add_argument("--methods", nargs="+", default=["affine", "piecewise_affine", "quantile_match"])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-zero-pooled", type=float, default=0.015)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    out_dir = args.out_dir or (run_dir / "refinement")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    x_val, y_val = loaded["splits"]["val"]
    y_val = y_val.reshape(-1)
    x_t = torch.from_numpy(x_val).to(device)

    run_cfg = run_dir / "config.yaml"
    merged = cfg
    if run_cfg.exists():
        with open(run_cfg) as f:
            merged = {**cfg, **yaml.safe_load(f)}

    gate, velocity, ckpt_meta = load_zifm_from_checkpoint(
        run_dir / "checkpoint.pt", merged, device
    )
    log_transform = load_log_transform(merged, run_dir=run_dir, checkpoint_meta=ckpt_meta)
    if log_transform is None:
        raise ValueError("Target refinement requires log_positive transform.")

    cal = None
    cal_path = run_dir / "gate_calibration.json"
    if cal_path.exists():
        cal = GateCalibration.load(cal_path)

    steps = int(merged.get("sample_steps", 50))
    print(f"Val multisample K={args.k_tune} for refinement fit ...")
    samples, p0 = sample_zifm_multi(
        gate, velocity, x_t, k=args.k_tune, steps=steps,
        log_positive=True,
        tail_scale=float(merged.get("tail_scale", 2.0)),
        log_transform=log_transform,
        calibration=cal,
    )
    np.save(out_dir / f"val_samples_k{args.k_tune}.npy", samples)

    fitters = {
        "affine": fit_affine,
        "piecewise_affine": fit_piecewise_affine,
        "quantile_match": fit_quantile_match,
    }
    summary = []
    for name in args.methods:
        if name not in fitters:
            raise ValueError(f"Unknown method: {name}")
        print(f"=== fit {name} ===")
        kwargs = {"max_zero_pooled": args.max_zero_pooled}
        if name == "quantile_match":
            ref, report = fitters[name](y_val, samples, log_transform)
        else:
            ref, report = fitters[name](y_val, samples, log_transform, **kwargs)
        ref.save(out_dir / f"target_refinement_{name}.json")
        (out_dir / f"fit_report_{name}.json").write_text(json.dumps(report, indent=2, default=float))
        adj = apply_target_refinement(samples, log_transform, ref)
        from src.metrics.multi_sample import compute_multisample_metrics

        m = compute_multisample_metrics(y_val, adj, gate_p0=p0)
        row = {
            "method": name,
            "mean_rmse": m["mean_rmse"],
            "mean_mae": m["mean_mae"],
            "zero_mass_error_pooled": m["zero_mass_error_pooled"],
            "positive_wasserstein": m["positive_wasserstein"],
            "positive_tail_quantile_error": m["positive_tail_quantile_error"],
        }
        summary.append(row)
        print(json.dumps(row, indent=2))

    (out_dir / "fit_summary_val.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote refinements to {out_dir}")


if __name__ == "__main__":
    main()

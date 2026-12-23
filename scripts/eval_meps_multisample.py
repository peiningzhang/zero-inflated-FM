#!/usr/bin/env python3
"""Multi-sample MEPS evaluation: K draws per X."""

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

from src.data.loaders import load_dataset
from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


def load_models(cfg: dict, run_dir: Path, device: torch.device):
    run_cfg = run_dir / "config.yaml"
    merged = cfg
    if run_cfg.exists():
        with open(run_cfg) as f:
            merged = {**cfg, **yaml.safe_load(f)}
    gate, velocity, meta = load_zifm_from_checkpoint(
        run_dir / "checkpoint.pt", merged, device
    )
    return gate, velocity, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--k-values", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--use-calibration", action="store_true")
    parser.add_argument("--sample-steps", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    x_test, y_test = loaded["splits"]["test"]
    x_t = torch.from_numpy(x_test).to(device)

    gate, velocity, ckpt_meta = load_models(cfg, args.run_dir, device)
    steps = args.sample_steps or int(cfg.get("sample_steps", 50))
    log_positive = bool(cfg.get("log_positive", False))
    tail_scale = float(cfg.get("tail_scale", 1.0))
    log_transform = load_log_transform(cfg, run_dir=args.run_dir, checkpoint_meta=ckpt_meta)

    calibration = None
    if args.use_calibration:
        cal_path = args.run_dir / "gate_calibration.json"
        if not cal_path.exists():
            raise FileNotFoundError(f"Missing {cal_path}; run fit_gate_calibration.py first")
        calibration = GateCalibration.load(cal_path)

    results = {
        "method": cfg["method"],
        "run_dir": str(args.run_dir),
        "zifm_arch": ckpt_meta.get("zifm_arch", cfg.get("zifm_arch", "baseline")),
        "log_transform": log_transform.to_dict() if log_transform else None,
        "use_calibration": args.use_calibration,
        "calibration_method": calibration.method if calibration else "none",
        "by_k": {},
    }

    for k in args.k_values:
        t0 = time.perf_counter()
        samples, p0 = sample_zifm_multi(
            gate, velocity, x_t, k=k, steps=steps,
            log_positive=log_positive, tail_scale=tail_scale,
            log_transform=log_transform,
            calibration=calibration,
        )
        elapsed = time.perf_counter() - t0
        metrics = compute_multisample_metrics(y_test, samples, gate_p0=p0)
        metrics["total_sampling_sec"] = elapsed
        metrics["sec_per_draw"] = elapsed / (len(y_test) * k)
        block = dict(metrics)
        block["zifm_arch"] = results["zifm_arch"]
        results["by_k"][str(k)] = block
        (args.run_dir / f"metrics_k{k}.json").write_text(json.dumps(block, indent=2))
        print(
            f"K={k}: mean_rmse={metrics['mean_rmse']:.1f} "
            f"zero_pool={metrics['zero_mass_error_pooled']:.4f} "
            f"pos_w={metrics['positive_wasserstein']:.1f} "
            f"tail_q={metrics.get('positive_tail_quantile_error', float('nan')):.1f}"
        )

    out = args.out or (
        args.run_dir / (
            "multisample_cal_by_k.json" if args.use_calibration else "multisample_by_k.json"
        )
    )
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tune inference tail_scale (and optional positive multiplier) on MEPS val for ZIFM-gated FM."""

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
from src.zi_tabcascade.gate_fm_diag import sample_multisample
from src.zi_tabcascade.model import ConditionalCascade, _xy
from src.zi_tabcascade.tail_calibration import (
    TailCalibration,
    fit_positive_multiplier,
    sweep_inference_tail_scale,
)
from src.zifm.frozen_sampler import FrozenZIFMSampler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/zi_tc_zifm_gate_control.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--scales", type=float, nargs="+", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(
        cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    )
    run_dir = ROOT / (args.checkpoint or cfg["run_dir"])
    out_dir = args.out_dir or ROOT / cfg.get("eval_run_dir", cfg["run_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    scales = args.scales or cfg.get(
        "tail_scale_grid",
        [1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0],
    )
    train_scale = float(cfg.get("tail_scale", 2.0))

    loaded = load_dataset(cfg)
    x_val, y_val = _xy(loaded["splits"]["val"])
    y_val = y_val.reshape(-1)

    model = ConditionalCascade.load(run_dir, device=device, cfg=cfg)
    cal_path = ROOT / cfg.get("zifm_calibration", "runs/meps_zifm_resume/gate_calibration.json")
    zifm = FrozenZIFMSampler.from_run(
        ROOT,
        ROOT / cfg.get("zifm_gate_config", "configs/meps_zifm_resume.yaml"),
        ROOT / cfg.get("zifm_gate_checkpoint", "runs/meps_zifm_resume/checkpoint.pt"),
        device,
        cal_path if cal_path.exists() else None,
    )

    def sample_at_scale(scale: float) -> np.ndarray:
        tc = TailCalibration(
            method="inference_scale",
            training_tail_scale=train_scale,
            inference_tail_scale=scale,
        )
        samples, _ = sample_multisample(
            model,
            x_val,
            None,
            k=args.k,
            steps=int(cfg.get("sample_steps", 50)),
            mode="zifm_gate",
            zifm=zifm,
            tail_cal=tc,
        )
        return samples

    print(f"Tuning inference_tail_scale on n_val={len(y_val)}, K={args.k} ...")
    sweep = sweep_inference_tail_scale(
        y_val,
        sample_at_scale,
        scales,
        k=args.k,
        max_zero_pooled=float(cfg.get("tail_tune_max_zero_pooled", 0.02)),
    )
    cal: TailCalibration = sweep["calibration"]
    cal.training_tail_scale = train_scale

    best_scale = cal.inference_tail_scale
    base_samples = sample_at_scale(best_scale)
    mult_grid = cfg.get("positive_multiplier_grid", [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15])
    mult_sweep = fit_positive_multiplier(
        y_val,
        base_samples,
        mult_grid,
        max_zero_pooled=float(cfg.get("tail_tune_max_zero_pooled", 0.02)),
    )
    cal.positive_multiplier = float(mult_sweep["chosen"]["positive_multiplier"])
    if cal.positive_multiplier != 1.0:
        cal.method = "inference_scale"

    cal.save(out_dir / "tail_calibration.json")
    report = {
        "n_val": len(y_val),
        "k_tune": args.k,
        "training_tail_scale": train_scale,
        "scale_grid": sweep["grid"],
        "scale_chosen": sweep["chosen"],
        "multiplier_grid": mult_sweep["grid"],
        "multiplier_chosen": mult_sweep["chosen"],
        "calibration": json.loads((out_dir / "tail_calibration.json").read_text()),
    }
    (out_dir / "tail_calibration_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["calibration"], indent=2))
    print(f"Wrote {out_dir / 'tail_calibration.json'}")


if __name__ == "__main__":
    main()

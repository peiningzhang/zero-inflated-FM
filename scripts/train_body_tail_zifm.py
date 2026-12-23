#!/usr/bin/env python3
"""Train tail exceedance head; calibrate on val; body = frozen logstd ZIFM."""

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
from src.zifm.body_tail import (
    BodyTailCalibration,
    TailExceedanceHead,
    calibrate_body_tail,
    fit_threshold,
    train_tail_head,
)
from src.zifm.frozen_sampler import FrozenZIFMSampler
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    x_dim = loaded["x_dim"]
    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))

    body_run = ROOT / cfg["body_run_dir"]
    body_cfg_path = ROOT / cfg.get("body_config", "configs/meps_zifm_logstd.yaml")
    with open(body_cfg_path) as f:
        body_cfg = yaml.safe_load(f)
    frozen = FrozenZIFMSampler.from_run(
        ROOT, body_cfg_path, body_run / "checkpoint.pt", device,
        body_run / "gate_calibration.json",
    )

    q_level = float(cfg.get("tail_quantile_level", 0.9))
    threshold = fit_threshold(splits["train"][1], q_level)
    (run_dir / "threshold.json").write_text(json.dumps({"threshold": threshold, "level": q_level}, indent=2))

    head = TailExceedanceHead(x_dim, int(cfg.get("hidden", 128))).to(device)
    hist = train_tail_head(
        head, splits["train"][0], splits["train"][1], threshold, device,
        epochs=int(cfg.get("tail_epochs", 30)),
    )
    torch.save({"tail_head": head.state_dict(), "threshold": threshold}, run_dir / "tail_head.pt")

    gate, velocity, meta = load_zifm_from_checkpoint(body_run / "checkpoint.pt", body_cfg, device)
    log_t = load_log_transform(body_cfg, run_dir=body_run, checkpoint_meta=meta)
    cal_gate = GateCalibration.load(body_run / "gate_calibration.json")
    x_val, y_val = splits["val"]
    x_t = torch.from_numpy(x_val).to(device)
    k_tune = int(cfg.get("k_tune", 50))
    steps = int(cfg.get("sample_steps", 50))
    body_samples, _ = sample_zifm_multi(
        gate, velocity, x_t, k=k_tune, steps=steps,
        log_positive=False, log_transform=log_t, calibration=cal_gate,
    )
    bt_cal, grid = calibrate_body_tail(
        y_val, body_samples, x_val, head, threshold, device,
        mass_grid=cfg.get("mass_grid"),
        severity_grid=cfg.get("severity_grid"),
    )
    bt_cal.quantile_level = q_level
    bt_cal.save(run_dir / "body_tail_calibration.json")
    (run_dir / "calibration_grid.json").write_text(json.dumps(grid, indent=2))
    (run_dir / "train_meta.json").write_text(json.dumps({"tail_history": hist}, indent=2))
    print(f"threshold={threshold:.1f} cal={bt_cal.to_dict()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fit temperature / isotonic gate calibration on MEPS validation split."""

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
from src.zifm.gate_calibration import fit_gate_calibrators
from src.zifm.cond_residual import load_cond_residual_ckpt
from src.zifm.nets import load_zifm_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    x_val, y_val = loaded["splits"]["val"]
    run_cfg = args.run_dir / "config.yaml"
    merged = cfg
    if run_cfg.exists():
        with open(run_cfg) as f:
            merged = {**cfg, **yaml.safe_load(f)}
    ckpt_raw = torch.load(args.run_dir / "checkpoint.pt", map_location=device, weights_only=False)
    if ckpt_raw.get("branch") == "cond_residual":
        gate, _, _, _ = load_cond_residual_ckpt(
            args.run_dir / "checkpoint.pt", device, int(merged.get("hidden", 256))
        )
    else:
        gate, _, _ = load_zifm_from_checkpoint(
            args.run_dir / "checkpoint.pt", merged, device
        )
    gate.eval()

    x_t = torch.from_numpy(x_val).to(device)
    with torch.no_grad():
        logits = gate(x_t).cpu().numpy()
    labels = (y_val <= 0).astype(np.float32)

    result = fit_gate_calibrators(logits, labels)
    chosen = result["chosen"]
    out_dir = args.run_dir
    chosen.save(out_dir / "gate_calibration.json")

    report = {
        "chosen_method": chosen.method,
        "brier": result["brier"],
        "temperature": chosen.temperature if chosen.method == "temperature" else None,
        "n_val": int(len(labels)),
        "val_zero_rate": float(labels.mean()),
    }
    (out_dir / "gate_calibration_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

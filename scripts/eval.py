#!/usr/bin/env python3
"""Evaluate trained model on synthetic test split."""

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
from src.metrics.evaluate import compute_metrics
from src.models.mlp import VelocityMLP, ZeroGateMLP
from src.zifm.flow import sample_cfm, sample_zifm
from src.zifm.positive_transform import load_log_transform


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    steps = int(cfg.get("sample_steps", 50))
    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    x_dim = loaded["x_dim"]
    x_test, y_test = splits["test"]
    x_t = torch.from_numpy(x_test).to(device)

    ckpt = torch.load(args.run_dir / "checkpoint.pt", map_location=device, weights_only=True)
    method = cfg["method"]

    hidden = int(cfg.get("hidden", 128))
    log_positive = bool(cfg.get("log_positive", False))
    tail_scale = float(cfg.get("tail_scale", 1.0))
    log_transform = load_log_transform(
        cfg, run_dir=args.run_dir, checkpoint_meta=ckpt if isinstance(ckpt, dict) else None
    )
    if method == "zifm":
        gate = ZeroGateMLP(x_dim, hidden).to(device)
        velocity = VelocityMLP(x_dim, hidden).to(device)
        gate.load_state_dict(ckpt["gate"])
        velocity.load_state_dict(ckpt["velocity"])
        gate.eval()
        velocity.eval()
        y_pred, elapsed, nfe = sample_zifm(
            gate, velocity, x_t, steps=steps,
            log_positive=log_positive, tail_scale=tail_scale,
            log_transform=log_transform,
        )
    else:
        velocity = VelocityMLP(x_dim, hidden).to(device)
        velocity.load_state_dict(ckpt["velocity"])
        velocity.eval()
        y_pred, elapsed, nfe = sample_cfm(
            velocity, x_t, steps=steps,
            log_positive=log_positive, tail_scale=tail_scale,
            log_transform=log_transform,
        )

    y_pred_np = y_pred.cpu().numpy().reshape(-1)
    metrics = compute_metrics(
        y_test,
        y_pred_np,
        x_test,
        sample_time=elapsed,
        nfe=nfe,
    )
    metrics["method"] = method
    out_path = args.run_dir / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

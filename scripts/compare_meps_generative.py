#!/usr/bin/env python3
"""RMSE/MAE of ZIFM samples vs held-out Y on MEPS test set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.models.mlp import VelocityMLP, ZeroGateMLP
from src.zifm.flow import sample_cfm, sample_zifm


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    x_test, y_test = loaded["splits"]["test"]
    x_t = torch.from_numpy(x_test).to(device)
    hidden = int(cfg.get("hidden", 128))
    steps = int(cfg.get("sample_steps", 50))
    log_positive = bool(cfg.get("log_positive", False))
    method = cfg["method"]

    ckpt = torch.load(args.run_dir / "checkpoint.pt", map_location=device, weights_only=True)

    if method == "zifm":
        gate = ZeroGateMLP(loaded["x_dim"], hidden).to(device)
        velocity = VelocityMLP(loaded["x_dim"], hidden).to(device)
        gate.load_state_dict(ckpt["gate"])
        velocity.load_state_dict(ckpt["velocity"])
        gate.eval()
        velocity.eval()
        y_pred, _, _ = sample_zifm(gate, velocity, x_t, steps=steps, log_positive=log_positive)
    else:
        velocity = VelocityMLP(loaded["x_dim"], hidden).to(device)
        velocity.load_state_dict(ckpt["velocity"])
        velocity.eval()
        y_pred, _, _ = sample_cfm(velocity, x_t, steps=steps, log_positive=log_positive)

    pred = y_pred.cpu().numpy().reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))

    out = {
        "method": method,
        "rmse": rmse,
        "mae": mae,
        "run_dir": str(args.run_dir),
    }
    path = args.out or (args.run_dir / "prediction_metrics.json")
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

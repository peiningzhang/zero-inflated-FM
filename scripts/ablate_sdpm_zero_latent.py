#!/usr/bin/env python3
"""Compare Bernoulli gate vs continuous zero latent on MEPS val (ablation only)."""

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
from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.flow import gate_prob_zero, integrate_velocity
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform
from src.zifm.sdpm_zero import bernoulli_zero_mask, continuous_zero_mask
def sample_with_mask(
    gate, velocity, x, log_transform, steps, mask_fn, calibration, temperature=1.0,
) -> np.ndarray:
    device = x.device
    logits = gate(x)
    if mask_fn == "continuous":
        w = continuous_zero_mask(logits, calibration, temperature=temperature)
        y_noise = torch.randn(x.shape[0], 1, device=device)
        y_pos, _ = integrate_velocity(velocity, x, y_noise, steps)
        z = y_pos
        if log_transform is not None:
            y_dollars = log_transform.inverse(y_pos)
        else:
            y_dollars = y_pos
        y = (1.0 - w.unsqueeze(-1)) * y_dollars.clamp(min=0)
    else:
        p0 = gate_prob_zero(gate, x, calibration)
        bern = torch.rand_like(p0) < p0
        y_noise = torch.randn(x.shape[0], 1, device=device)
        y_pos, _ = integrate_velocity(velocity, x, y_noise, steps)
        if log_transform is not None:
            y_pos = log_transform.inverse(y_pos).clamp(min=0)
        else:
            y_pos = y_pos.clamp(min=0)
        y = torch.where(bern.unsqueeze(-1), torch.zeros_like(y_pos), y_pos)
    return y.cpu().numpy().reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/meps_zifm_logstd.yaml"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/meps_zifm_logstd"))
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_dir = ROOT / args.run_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    x_val, y_val = loaded["splits"]["val"]
    y_val = y_val.reshape(-1)
    x_t = torch.from_numpy(x_val).to(device)

    gate, velocity, meta = load_zifm_from_checkpoint(
        run_dir / "checkpoint.pt", cfg, device
    )
    log_transform = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=meta)
    cal = GateCalibration.load(run_dir / "gate_calibration.json")
    steps = int(cfg.get("sample_steps", 50))

    rows = []
    for mode in ("bernoulli", "continuous"):
        chunks = []
        for _ in range(args.k):
            y = sample_with_mask(
                gate, velocity, x_t, log_transform, steps, mode, cal,
                temperature=0.5 if mode == "continuous" else 1.0,
            )
            chunks.append(y)
        samples = np.stack(chunks, axis=1)
        p0 = gate_prob_zero(gate, x_t, cal).cpu().numpy()
        m = compute_multisample_metrics(y_val, samples, gate_p0=p0)
        rows.append({
            "mode": mode,
            "gate_brier": m["gate_brier"],
            "zero_mass_error_pooled": m["zero_mass_error_pooled"],
            "mean_rmse": m["mean_rmse"],
        })

    out = run_dir / "refinement" / "sdpm_zero_ablation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    b = rows[0]
    c = rows[1]
    ok = (
        c["zero_mass_error_pooled"] <= 0.015
        and abs(c["gate_brier"] - b["gate_brier"]) < 0.002
    )
    print(f"continuous matches bernoulli gate quality: {ok}")


if __name__ == "__main__":
    main()

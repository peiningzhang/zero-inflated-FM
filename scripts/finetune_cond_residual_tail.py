#!/usr/bin/env python3
"""Tail-weighted fine-tune cond_residual velocity; gate frozen."""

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
from src.data.synthetic import make_loader
from src.metrics.branch_metrics import eval_branch_metrics
from src.zifm.cond_residual import (
    CondResidualMeta,
    calibrate_inference_r_tail_scale,
    load_cond_residual_ckpt,
    save_cond_residual_ckpt,
    train_epoch_cond_residual_tail_ft,
)
from src.zifm.gate_calibration import GateCalibration


def eval_val(gate, velocity, moment, x_val, y_val, device, scale, cal, k, steps, r_scale):
    from src.zifm.cond_residual import sample_cond_residual_multi
    x_t = torch.from_numpy(x_val).to(device)
    samples, p0 = sample_cond_residual_multi(
        gate, velocity, moment, x_t, k, steps, scale, cal, r_tail_scale=r_scale
    )
    return eval_branch_metrics(y_val.reshape(-1), samples, p0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    x_dim = loaded["x_dim"]

    init_dir = ROOT / cfg["init_run_dir"]
    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))

    hidden = int(cfg.get("hidden", 256))
    gate, velocity, moment, meta = load_cond_residual_ckpt(
        init_dir / "checkpoint.pt", device, hidden
    )
    scale = float(meta.get("tail_scale", 2.0))
    cal = GateCalibration.load(init_dir / "gate_calibration.json")
    import shutil
    shutil.copy(init_dir / "gate_calibration.json", run_dir / "gate_calibration.json")

    loader = make_loader(*splits["train"], int(cfg["batch_size"]), shuffle=True)
    opt_v = torch.optim.Adam(velocity.parameters(), lr=float(cfg.get("lr", 5e-4)))
    epochs = int(cfg.get("epochs", 40))
    tq = float(cfg.get("tail_quantile", 0.9))
    tw = float(cfg.get("tail_weight", 2.0))

    best = {"score": float("inf"), "epoch": 0}
    history = []
    for ep in range(1, epochs + 1):
        stats = train_epoch_cond_residual_tail_ft(
            gate, velocity, moment, loader, opt_v, device, scale,
            tail_quantile=tq, tail_weight=tw,
        )
        stats["epoch"] = ep
        val_m = eval_val(
            gate, velocity, moment, splits["val"][0], splits["val"][1],
            device, scale, cal, int(cfg.get("val_k", 50)), int(cfg.get("sample_steps", 50)), 1.0,
        )
        score = (
            float(cfg.get("w_rmse", 0.4)) * val_m["mean_rmse"]
            + float(cfg.get("w_pos_w", 0.3)) * val_m["positive_wasserstein"]
            + float(cfg.get("w_tail", 0.3)) * val_m["positive_tail_quantile_error"]
        )
        stats["val_composite"] = score
        stats["val_rmse"] = val_m["mean_rmse"]
        stats["val_tail_q"] = val_m["positive_tail_quantile_error"]
        history.append(stats)
        print(stats)
        if score < best["score"]:
            best = {"score": score, "epoch": ep, "metrics": val_m}
            cr_meta = CondResidualMeta(
                tail_scale=scale,
                moment_epochs=int(meta.get("moment_epochs", 20)),
                inference_r_tail_scale=1.0,
            )
            save_cond_residual_ckpt(
                run_dir / "checkpoint.pt", gate, velocity, moment, x_dim, cr_meta
            )
            (run_dir / "best_val_metrics.json").write_text(
                json.dumps(val_m, indent=2, default=float)
            )

    if cfg.get("calibrate_r_tail_scale", True):
        best_r, grid = calibrate_inference_r_tail_scale(
            gate, velocity, moment, splits["val"][0], splits["val"][1],
            device, scale, cal,
            scales=cfg.get("r_tail_scale_grid"),
            k=int(cfg.get("val_k", 50)),
            steps=int(cfg.get("sample_steps", 50)),
        )
        ckpt_meta = CondResidualMeta(
            tail_scale=scale,
            moment_epochs=int(meta.get("moment_epochs", 20)),
            inference_r_tail_scale=best_r,
        )
        save_cond_residual_ckpt(
            run_dir / "checkpoint.pt", gate, velocity, moment, x_dim, ckpt_meta
        )
        (run_dir / "r_tail_scale_calibration.json").write_text(
            json.dumps({"chosen": best_r, "grid": grid}, indent=2, default=float)
        )
        print(f"inference_r_tail_scale={best_r}")

    (run_dir / "train_meta.json").write_text(
        json.dumps({"history": history, "best": best}, indent=2, default=float)
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Distributional fine-tune logstd ZIFM velocity; gate frozen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.data.synthetic import make_loader
from src.zifm.dist_finetune import (
    DistFTConfig,
    eval_dist_ft_val,
    train_epoch_dist_ft,
    val_composite_score,
)
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint, save_zifm_checkpoint
from src.zifm.positive_transform import load_log_transform


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    x_dim = loaded["x_dim"]

    init_dir = ROOT / cfg["init_run_dir"]
    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))

    with open(init_dir / "config.yaml") as f:
        init_cfg = yaml.safe_load(f)
    gate, velocity, ckpt_meta = load_zifm_from_checkpoint(
        init_dir / "checkpoint.pt", init_cfg, device
    )
    log_transform = load_log_transform(init_cfg, run_dir=init_dir, checkpoint_meta=ckpt_meta)
    cal_path = init_dir / "gate_calibration.json"
    cal = GateCalibration.load(cal_path)
    import shutil
    shutil.copy(cal_path, run_dir / "gate_calibration.json")

    for p in gate.parameters():
        p.requires_grad_(False)

    dcfg = DistFTConfig(
        lambda_energy=float(cfg.get("lambda_energy", 0.05)),
        lambda_tail=float(cfg.get("lambda_tail", 0.1)),
        sample_k_penalty=int(cfg.get("sample_k_penalty", 8)),
        w_rmse=float(cfg.get("w_rmse", 0.4)),
        w_pos_w=float(cfg.get("w_pos_w", 0.3)),
        w_tail=float(cfg.get("w_tail", 0.3)),
    )
    (run_dir / "dist_ft_config.json").write_text(json.dumps(dcfg.to_dict(), indent=2))

    loader = make_loader(*splits["train"], int(cfg["batch_size"]), shuffle=True)
    opt = torch.optim.Adam(velocity.parameters(), lr=float(cfg.get("lr", 5e-4)))
    epochs = int(cfg.get("epochs", 40))
    tail_scale = float(cfg.get("tail_scale", 2.0))

    best_score = float("inf")
    best_ep = 0
    history = []
    for ep in range(1, epochs + 1):
        stats = train_epoch_dist_ft(
            gate, velocity, loader, opt, device, log_transform, dcfg, tail_scale
        )
        stats["epoch"] = ep
        val_m = eval_dist_ft_val(
            gate, velocity, splits["val"][0], splits["val"][1], device,
            log_transform, cal, k=int(cfg.get("val_k", 50)), steps=int(cfg.get("sample_steps", 50)),
            tail_scale=tail_scale,
        )
        score = val_composite_score(val_m, dcfg)
        stats["val_composite"] = score
        stats["val_rmse"] = val_m["mean_rmse"]
        stats["val_tail_q"] = val_m.get("positive_tail_quantile_error")
        history.append(stats)
        print(f"epoch {ep}: {stats}")
        if score < best_score:
            best_score = score
            best_ep = ep
            merged = {**init_cfg, **cfg, "branch": "dist_ft", "best_val_composite": score}
            save_zifm_checkpoint(
                run_dir / "checkpoint.pt", gate, velocity, merged, x_dim, log_transform=log_transform
            )
            (run_dir / "best_val_metrics.json").write_text(json.dumps(val_m, indent=2, default=float))

    (run_dir / "train_meta.json").write_text(
        json.dumps({"history": history, "best_epoch": best_ep, "best_val_composite": best_score}, indent=2)
    )
    print(f"Best ep {best_ep} composite={best_score:.2f}")


if __name__ == "__main__":
    main()

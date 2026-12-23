#!/usr/bin/env python3
"""Resume ZIFM training from checkpoint (extra epochs, optional lower lr)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

from src.data.loaders import load_dataset
from src.data.synthetic import make_loader, zero_rate
from src.zifm.flow import train_epoch_zifm
from src.zifm.nets import (
    load_zifm_from_checkpoint,
    maybe_update_dual_threshold,
    save_zifm_checkpoint,
    zifm_trainable_parameters,
)
from src.zifm.positive_transform import load_log_transform


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--init-run-dir", type=Path, required=True)
    parser.add_argument("--extra-epochs", type=int, default=80)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    x_dim = loaded["x_dim"]
    hidden = int(cfg.get("hidden", 128))
    lr = float(cfg.get("lr", 1e-3))
    log_positive = bool(cfg.get("log_positive", False))
    tail_scale = float(cfg.get("tail_scale", 1.0))
    lambda_gate = float(cfg.get("lambda_gate", 1.0))
    lambda_cfm = float(cfg.get("lambda_cfm", 1.0))

    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))

    init_cfg_path = args.init_run_dir / "config.yaml"
    init_cfg = cfg
    if init_cfg_path.exists():
        with open(init_cfg_path) as f:
            init_cfg = yaml.safe_load(f)
    gate, velocity, ckpt_meta = load_zifm_from_checkpoint(
        args.init_run_dir / "checkpoint.pt", init_cfg, device
    )
    log_transform = load_log_transform(
        init_cfg, run_dir=args.init_run_dir, checkpoint_meta=ckpt_meta
    )
    if log_transform is not None:
        log_transform.save(run_dir / "log_transform.json")
    arch = str(cfg.get("zifm_arch", init_cfg.get("zifm_arch", "baseline")))
    train_loader = make_loader(*splits["train"], cfg["batch_size"], shuffle=True)
    maybe_update_dual_threshold(velocity, train_loader)
    gate_params, vel_params = zifm_trainable_parameters(gate, velocity, arch)
    opt_g = torch.optim.Adam(gate_params, lr=lr)
    opt_v = torch.optim.Adam(vel_params, lr=lr)

    history = []
    start = int(cfg.get("start_epoch", 0))
    for ep in range(1, args.extra_epochs + 1):
        global_ep = start + ep
        stats = train_epoch_zifm(
            gate, velocity, train_loader, opt_g, opt_v, device,
            lambda_gate=lambda_gate, lambda_cfm=lambda_cfm,
            log_positive=log_positive, tail_scale=tail_scale,
            log_transform=log_transform,
        )
        stats["epoch"] = global_ep
        history.append(stats)
        print(f"epoch {global_ep}: {stats}")

    save_zifm_checkpoint(
        run_dir / "checkpoint.pt", gate, velocity, cfg, x_dim,
        log_transform=log_transform,
    )
    meta = {
        "resumed_from": str(args.init_run_dir),
        "extra_epochs": args.extra_epochs,
        "train_zero_rate": zero_rate(splits["train"][1]),
        "history": history,
    }
    (run_dir / "train_resume_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {run_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()

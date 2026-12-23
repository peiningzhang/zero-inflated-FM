#!/usr/bin/env python3
"""Train ZIFM or vanilla CFM on synthetic benchmark."""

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
from src.data.synthetic import make_loader, zero_rate
from src.models.mlp import VelocityMLP
from src.zifm.flow import train_epoch_vanilla, train_epoch_zifm
from src.zifm.nets import (
    build_zifm_models,
    maybe_update_dual_threshold,
    save_zifm_checkpoint,
    zifm_trainable_parameters,
)
from src.zifm.positive_transform import resolve_log_transform


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    x_dim = loaded["x_dim"]

    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))

    train_loader = make_loader(*splits["train"], cfg["batch_size"], shuffle=True)
    val_x, val_y = splits["val"]

    method = cfg["method"]
    hidden = int(cfg.get("hidden", 128))
    lr = float(cfg.get("lr", 1e-3))
    epochs = int(cfg["epochs"])
    log_positive = bool(cfg.get("log_positive", False))
    tail_scale = float(cfg.get("tail_scale", 1.0))
    lambda_gate = float(cfg.get("lambda_gate", 1.0))
    lambda_cfm = float(cfg.get("lambda_cfm", 1.0))
    log_transform = resolve_log_transform(cfg, splits["train"][1])
    if log_transform is not None:
        log_transform.save(run_dir / "log_transform.json")
        print(f"log_transform: {log_transform.to_dict()}")

    if method == "zifm":
        arch = str(cfg.get("zifm_arch", "baseline"))
        gate, velocity = build_zifm_models(cfg, x_dim)
        gate.to(device)
        velocity.to(device)
        maybe_update_dual_threshold(velocity, train_loader)
        gate_params, vel_params = zifm_trainable_parameters(gate, velocity, arch)
        opt_g = torch.optim.Adam(gate_params, lr=lr)
        opt_v = torch.optim.Adam(vel_params, lr=lr)
        history = []
        for ep in range(1, epochs + 1):
            stats = train_epoch_zifm(
                gate, velocity, train_loader, opt_g, opt_v, device,
                lambda_gate=lambda_gate, lambda_cfm=lambda_cfm,
                log_positive=log_positive, tail_scale=tail_scale,
                log_transform=log_transform,
            )
            stats["epoch"] = ep
            stats["zifm_arch"] = arch
            history.append(stats)
            print(f"epoch {ep}: {stats}")
        save_zifm_checkpoint(
            run_dir / "checkpoint.pt", gate, velocity, cfg, x_dim,
            log_transform=log_transform,
        )
    elif method == "vanilla_cfm":
        velocity = VelocityMLP(x_dim, hidden).to(device)
        opt = torch.optim.Adam(velocity.parameters(), lr=lr)
        history = []
        for ep in range(1, epochs + 1):
            stats = train_epoch_vanilla(
                velocity, train_loader, opt, device,
                log_positive=log_positive, tail_scale=tail_scale,
                log_transform=log_transform,
            )
            stats["epoch"] = ep
            history.append(stats)
            print(f"epoch {ep}: {stats}")
        ckpt = {"velocity": velocity.state_dict(), "x_dim": x_dim}
        if log_transform is not None:
            ckpt["log_transform"] = log_transform.to_dict()
        torch.save(ckpt, run_dir / "checkpoint.pt")
    else:
        raise ValueError(f"Unknown method: {method}")

    meta = {
        "method": method,
        "dataset": loaded["dataset"],
        "train_zero_rate": zero_rate(splits["train"][1]),
        "val_zero_rate": zero_rate(val_y),
        "history": history,
    }
    (run_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved checkpoint to {run_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()

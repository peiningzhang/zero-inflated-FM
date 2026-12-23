#!/usr/bin/env python3
"""Train conditional residual ZIFM branch."""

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
from src.models.mlp import VelocityMLP, ZeroGateMLP
from src.zifm.cond_residual import (
    CondLogMomentHead,
    CondResidualMeta,
    save_cond_residual_ckpt,
    train_epoch_cond_residual,
    train_moment_head,
)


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
    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))

    hidden = int(cfg.get("hidden", 256))
    scale = float(cfg.get("tail_scale", 2.0))
    lr = float(cfg.get("lr", 1e-3))
    epochs = int(cfg.get("epochs", 120))
    moment_epochs = int(cfg.get("moment_epochs", 20))

    loader = make_loader(*splits["train"], int(cfg["batch_size"]), shuffle=True)
    gate = ZeroGateMLP(x_dim, hidden).to(device)
    velocity = VelocityMLP(x_dim, hidden).to(device)
    moment = CondLogMomentHead(x_dim, hidden).to(device)

    opt_m = torch.optim.Adam(moment.parameters(), lr=lr)
    print(f"=== moment head {moment_epochs} ep ===")
    mh = []
    for ep in range(1, moment_epochs + 1):
        loss = train_moment_head(moment, loader, opt_m, device, scale)
        mh.append({"epoch": ep, "moment_loss": loss})
        print(f"moment {ep}: {loss:.4f}")

    opt_g = torch.optim.Adam(gate.parameters(), lr=lr)
    opt_v = torch.optim.Adam(velocity.parameters(), lr=lr)
    history = []
    for ep in range(1, epochs + 1):
        stats = train_epoch_cond_residual(
            gate, velocity, moment, loader, opt_g, opt_v, device, scale,
            lambda_gate=float(cfg.get("lambda_gate", 1.0)),
            lambda_cfm=float(cfg.get("lambda_cfm", 1.0)),
        )
        stats["epoch"] = ep
        history.append(stats)
        print(f"epoch {ep}: {stats}")

    meta = CondResidualMeta(tail_scale=scale, moment_epochs=moment_epochs)
    save_cond_residual_ckpt(run_dir / "checkpoint.pt", gate, velocity, moment, x_dim, meta)
    (run_dir / "train_meta.json").write_text(
        json.dumps({"moment_history": mh, "history": history, "train_zero_rate": zero_rate(splits["train"][1])}, indent=2)
    )
    print(f"Saved {run_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()

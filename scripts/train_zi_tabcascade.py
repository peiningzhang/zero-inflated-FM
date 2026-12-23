#!/usr/bin/env python3
"""Train ZI-TabCascade conditional cascade (stages 1a, 1b, 2)."""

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
from src.zi_tabcascade.model import (
    _xy,
    build_model_from_splits,
    build_train_optimizer,
    make_loader,
    setup_model_training,
)


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    dev_name = cfg.get("device", "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)

    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    stage = str(cfg["stage"])
    n_bins = int(cfg.get("n_positive_bins", 4))
    hidden = int(cfg.get("hidden", 128))
    lr = float(cfg.get("lr", 1e-3))
    epochs = int(cfg["epochs"])
    batch_size = int(cfg.get("batch_size", 256))

    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))

    model = build_model_from_splits(
        splits,
        stage=stage,
        cfg=cfg,
        n_positive_bins=n_bins,
        hidden=hidden,
        device=device,
    )
    setup_model_training(model, cfg, root=ROOT)
    if cfg.get("velocity_only"):
        print("velocity_only: training ZifmPositiveFM on y>0 (ZIFM-style), low-res frozen")
    if cfg.get("velocity_init_checkpoint"):
        print(f"velocity init from {cfg['velocity_init_checkpoint']}")

    x_tr, y_tr = _xy(splits["train"])
    train_loader = make_loader(
        x_tr,
        y_tr,
        batch_size,
        shuffle=True,
        tail_oversample_frac=float(cfg.get("tail_oversample_frac", 0.0)),
    )
    opt = build_train_optimizer(model, cfg)
    history = []
    for ep in range(1, epochs + 1):
        lam_low = 0.0 if cfg.get("velocity_only") else float(cfg.get("lambda_low", 1.0))
        stats = model.train_epoch(
            train_loader,
            opt,
            lambda_low=lam_low,
            lambda_high=float(cfg.get("lambda_high", 1.0)),
            lambda_zero=float(cfg.get("lambda_zero", 1.0)),
            lambda_bucket_cal=float(cfg.get("lambda_bucket_cal", 0.0)),
            lambda_mean=float(cfg.get("lambda_mean", 0.0)),
        )
        stats["epoch"] = ep
        history.append(stats)
        print(f"epoch {ep}: {stats}")

    model.save(run_dir)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()

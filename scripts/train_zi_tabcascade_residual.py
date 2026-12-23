#!/usr/bin/env python3
"""Train residual ZI-TabCascade (delta over frozen ZIFM base)."""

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
from src.zifm.frozen_sampler import FrozenZIFMSampler
from src.zi_tabcascade.residual_model import build_residual_from_splits, make_loader, _xy


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    torch.manual_seed(int(cfg.get("seed", 42)))
    dev_name = cfg.get("device", "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)

    loaded = load_dataset(cfg)
    splits = loaded["splits"]

    zifm_cfg = ROOT / cfg["zifm_config"]
    zifm_ckpt = ROOT / cfg["zifm_checkpoint"]
    zifm_cal = ROOT / cfg.get("zifm_calibration", "runs/meps_zifm_resume/gate_calibration.json")
    frozen = FrozenZIFMSampler.from_run(ROOT, zifm_cfg, zifm_ckpt, device, zifm_cal)

    model = build_residual_from_splits(splits, cfg, frozen, device=device)
    x_tr, y_tr = _xy(splits["train"])
    loader = make_loader(x_tr, y_tr, int(cfg.get("batch_size", 512)), shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
    epochs = int(cfg.get("epochs", 150))
    history = []
    for ep in range(1, epochs + 1):
        stats = model.train_epoch(
            loader,
            opt,
            lambda_low=float(cfg.get("lambda_low", 1.0)),
            lambda_high=float(cfg.get("lambda_high", 1.0)),
        )
        stats["epoch"] = ep
        history.append(stats)
        print(f"epoch {ep}: {stats}")

    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))
    model.save(run_dir)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()

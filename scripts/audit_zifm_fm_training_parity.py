#!/usr/bin/env python3
"""Audit why cascade-trained ZIFM-FM weights differ from standalone ZIFM checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.zi_tabcascade.training_parity_audit import run_training_parity_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cascade-config", type=Path, default=Path("configs/zi_tc_zifm_fm_2bin.yaml"))
    parser.add_argument("--cascade-run-dir", type=Path, default=None)
    parser.add_argument("--zifm-config", type=Path, default=Path("configs/meps_zifm_resume.yaml"))
    parser.add_argument("--zifm-checkpoint", type=Path, default=Path("runs/meps_zifm_resume/checkpoint.pt"))
    parser.add_argument("--zifm-calibration", type=Path, default=Path("runs/meps_zifm_resume/gate_calibration.json"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.cascade_config) as f:
        cfg = yaml.safe_load(f)
    run_dir = ROOT / (args.cascade_run_dir or cfg["run_dir"])
    out = args.out or (run_dir / "training_parity_audit.json")

    dev = cfg.get("device", "cuda")
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    device = torch.device(dev)

    report = run_training_parity_audit(
        ROOT / args.cascade_config,
        run_dir,
        ROOT / args.zifm_config,
        ROOT / args.zifm_checkpoint,
        ROOT / args.zifm_calibration,
        device=device,
        seed=args.seed,
    )
    out.write_text(json.dumps(report, indent=2))

    print("=== Training parity audit ===\n")
    for item in report["checklist"]:
        mark = item["status"].upper()
        print(f"[{mark}] {item['topic']}")
        if item["status"] != "match":
            print(f"  ZIFM: {item['zifm']}")
            print(f"  Cascade: {item['cascade']}")
            print(f"  Impact: {item['impact']}\n")

    print("Positive mask:", report["positive_mask"])
    print("Loader X/Y diff:", report["tensor_parity"])
    print("Cascade high vs direct cfm:", report["cascade_vs_direct_cfm"])
    print("Checkpoint loss/grad:", report["checkpoint_loss_grad"])
    print("\nRoot causes:")
    for r in report["root_causes_ranked"]:
        print(f"  - {r}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

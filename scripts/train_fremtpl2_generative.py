#!/usr/bin/env python3
"""Train ZIFM branches for freMTPL2 policy-level aggregate claim amount."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = "/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/fremtpl2_generative.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())

    common = {
        "dataset": "fremtpl2",
        "batch_size": int(cfg.get("batch_size", 2048)),
        "lr": float(cfg.get("lr", 0.001)),
        "hidden": int(cfg.get("hidden", 256)),
        "seed": int(cfg.get("seed", 42)),
        "sample_steps": int(cfg.get("sample_steps", 50)),
        "tail_scale": float(cfg.get("tail_scale", 2.0)),
        "device": "cuda",
    }
    resume_cfg = {
        **common,
        "method": "zifm",
        "epochs": int(cfg.get("epochs_resume", 40)),
        "log_positive": True,
        "lambda_gate": 1.0,
        "lambda_cfm": 1.0,
        "run_dir": "runs/fremtpl2_zifm_resume",
    }
    cond_cfg = {
        **common,
        "branch": "cond_residual",
        "method": "zifm",
        "moment_epochs": int(cfg.get("moment_epochs", 10)),
        "epochs": int(cfg.get("epochs_cond", 40)),
        "lambda_gate": 1.0,
        "lambda_cfm": 1.0,
        "run_dir": "runs/branches/cond_residual_fremtpl2",
    }
    dist_cfg = {
        **common,
        "branch": "dist_ft",
        "init_run_dir": "runs/fremtpl2_zifm_resume",
        "log_positive": True,
        "log_standardize": True,
        "epochs": int(cfg.get("epochs_dist_ft", 15)),
        "lr": float(cfg.get("lr_dist_ft", 0.0005)),
        "lambda_energy": 0.05,
        "lambda_tail": 0.1,
        "sample_k_penalty": 8,
        "w_rmse": 0.4,
        "w_pos_w": 0.3,
        "w_tail": 0.3,
        "val_k": 50,
        "run_dir": "runs/branches/dist_ft_fremtpl2",
    }

    stage_root = ROOT / cfg.get("run_dir", "runs/fremtpl2_generative")
    stage_root.mkdir(parents=True, exist_ok=True)
    stages = [
        ("resume", resume_cfg, "scripts/train.py", True),
        ("cond_residual", cond_cfg, "scripts/train_cond_residual_zifm.py", True),
        ("dist_ft", dist_cfg, "scripts/finetune_dist_zifm.py", False),
    ]
    for name, body, script, needs_cal in stages:
        run_path = ROOT / body["run_dir"]
        cfg_path = stage_root / f"{name}_train.yaml"
        cfg_path.write_text(yaml.dump(body))
        ckpt = run_path / "checkpoint.pt"
        if not ckpt.exists():
            print(f"[freMTPL2] train {name}...", flush=True)
            subprocess.run([PY, str(ROOT / script), "--config", str(cfg_path)], cwd=ROOT, check=True)
        else:
            print(f"[freMTPL2] skip {name} (checkpoint exists)", flush=True)
        if needs_cal and ckpt.exists() and not (run_path / "gate_calibration.json").exists():
            print(f"[freMTPL2] calibrate {name} gate...", flush=True)
            subprocess.run(
                [PY, str(ROOT / "scripts/fit_gate_calibration.py"), "--config", str(cfg_path), "--run-dir", str(run_path)],
                cwd=ROOT,
                check=True,
            )
    print("[freMTPL2] generative training done", flush=True)


if __name__ == "__main__":
    main()

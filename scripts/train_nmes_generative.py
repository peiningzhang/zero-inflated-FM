#!/usr/bin/env python3
"""Train resume + cond_residual + dist_ft for NMES generative protocol."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = "/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/nmes_generative.yaml"))
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    hidden = int(cfg.get("hidden", 256))
    batch_size = int(cfg.get("batch_size", 256))
    seed = int(cfg.get("seed", 42))
    tail_scale = float(cfg.get("tail_scale", 2.0))
    sample_steps = int(cfg.get("sample_steps", 50))

    resume_cfg = {
        "dataset": "nmes",
        "method": "zifm",
        "batch_size": batch_size,
        "epochs": int(cfg.get("epochs_resume", 80)),
        "lr": 0.001,
        "hidden": hidden,
        "seed": seed,
        "sample_steps": sample_steps,
        "log_positive": True,
        "tail_scale": tail_scale,
        "lambda_gate": 1.0,
        "lambda_cfm": 1.0,
        "device": "cuda",
        "run_dir": "runs/nmes_zifm_resume",
    }
    cond_cfg = {
        "branch": "cond_residual",
        "dataset": "nmes",
        "method": "zifm",
        "batch_size": batch_size,
        "moment_epochs": 20,
        "epochs": int(cfg.get("epochs_cond", 80)),
        "lr": 0.001,
        "hidden": hidden,
        "tail_scale": tail_scale,
        "lambda_gate": 1.0,
        "lambda_cfm": 1.0,
        "seed": seed,
        "sample_steps": sample_steps,
        "device": "cuda",
        "run_dir": "runs/branches/cond_residual_nmes",
    }
    dist_cfg = {
        "branch": "dist_ft",
        "dataset": "nmes",
        "init_run_dir": "runs/nmes_zifm_resume",
        "log_positive": True,
        "log_standardize": True,
        "tail_scale": tail_scale,
        "batch_size": batch_size,
        "epochs": int(cfg.get("epochs_dist_ft", 25)),
        "lr": 0.0005,
        "lambda_energy": 0.05,
        "lambda_tail": 0.1,
        "sample_k_penalty": 8,
        "w_rmse": 0.4,
        "w_pos_w": 0.3,
        "w_tail": 0.3,
        "val_k": 50,
        "sample_steps": sample_steps,
        "seed": seed,
        "device": "cuda",
        "run_dir": "runs/branches/dist_ft_nmes",
    }

    stage_root = ROOT / cfg.get("run_dir", "runs/nmes_generative")
    stage_root.mkdir(parents=True, exist_ok=True)

    for name, body, script, needs_cal in [
        ("resume", resume_cfg, "scripts/train.py", True),
        ("cond_residual", cond_cfg, "scripts/train_cond_residual_zifm.py", True),
        ("dist_ft", dist_cfg, "scripts/finetune_dist_zifm.py", False),
    ]:
        run_path = ROOT / body["run_dir"]
        ckpt = run_path / "checkpoint.pt"
        cfg_path = stage_root / f"{name}_train.yaml"
        cfg_path.write_text(yaml.dump(body))

        if name == "dist_ft":
            init_path = ROOT / body["init_run_dir"]
            if (init_path / "checkpoint.pt").exists() and not (init_path / "gate_calibration.json").exists():
                print("[nmes] fit gate calibration for dist_ft init (resume)...", flush=True)
                subprocess.run(
                    [PY, str(ROOT / "scripts/fit_gate_calibration.py"),
                     "--config", str(stage_root / "resume_train.yaml"),
                     "--run-dir", str(init_path)],
                    cwd=str(ROOT),
                    check=True,
                )

        if not ckpt.exists():
            print(f"[nmes] train {name}...", flush=True)
            subprocess.run(
                [PY, str(ROOT / script), "--config", str(cfg_path)],
                cwd=str(ROOT),
                check=True,
            )
        else:
            print(f"[nmes] skip {name} (checkpoint exists)", flush=True)

        if needs_cal and ckpt.exists() and not (run_path / "gate_calibration.json").exists():
            print(f"[nmes] fit gate calibration for {name}...", flush=True)
            subprocess.run(
                [PY, str(ROOT / "scripts/fit_gate_calibration.py"),
                 "--config", str(cfg_path), "--run-dir", str(run_path)],
                cwd=str(ROOT),
                check=True,
            )

    print("[nmes] generative training done", flush=True)


if __name__ == "__main__":
    main()

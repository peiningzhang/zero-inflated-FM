#!/usr/bin/env python3
"""Train resume + cond_residual + dist_ft for one synthetic benchmark cell."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = "/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python"


def cell_id(params: dict) -> str:
    return (
        f"z{params['zero_rate_scale']}_f{params['pos_family']}"
        f"_t{params['tail_heaviness']}_sx{int(params['sigma_x_dependent'])}"
    )


def base_cfg(n: int, x_dim: int, seed: int, params: dict, hidden: int) -> dict:
    return {
        "dataset": "synthetic",
        "n_samples": n,
        "x_dim": x_dim,
        "seed": seed,
        "synthetic_v2": params,
        "hidden": hidden,
        "batch_size": 256,
        "lr": 0.001,
        "sample_steps": 50,
        "device": "cuda",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/synthetic_generative_benchmark.yaml"))
    parser.add_argument("--cell", type=str, default=None, help="Cell id or 'all'")
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    n = int(cfg["n_samples"])
    x_dim = int(cfg["x_dim"])
    seed = int(cfg["seed"])
    hidden = int(cfg.get("hidden", 128))
    cells = cfg["pilot_cells"]
    if args.cell and args.cell != "all":
        cells = [c for c in cells if cell_id(c) == args.cell]
        if not cells:
            raise SystemExit(f"Unknown cell {args.cell}")

    for params in cells:
        cid = cell_id(params)
        cell_root = ROOT / cfg["run_dir"] / "cells" / cid
        cell_root.mkdir(parents=True, exist_ok=True)

        resume_dir = cell_root / "resume"
        cond_dir = cell_root / "cond_residual"
        dist_dir = cell_root / "dist_ft"

        resume_cfg = {
            **base_cfg(n, x_dim, seed, params, hidden),
            "method": "zifm",
            "epochs": int(cfg.get("epochs_resume", 40)),
            "run_dir": str(resume_dir.relative_to(ROOT)),
        }
        cond_cfg = {
            **base_cfg(n, x_dim, seed, params, hidden),
            "branch": "cond_residual",
            "method": "zifm",
            "epochs": int(cfg.get("epochs_cond", 40)),
            "moment_epochs": 10,
            "tail_scale": 1.0,
            "lambda_gate": 1.0,
            "lambda_cfm": 1.0,
            "run_dir": str(cond_dir.relative_to(ROOT)),
        }
        dist_cfg = {
            **base_cfg(n, x_dim, seed, params, hidden),
            "method": "zifm",
            "log_positive": True,
            "tail_scale": 1.0,
            "epochs": int(cfg.get("epochs_dist_ft", 15)),
            "init_run_dir": str(resume_dir.relative_to(ROOT)),
            "run_dir": str(dist_dir.relative_to(ROOT)),
        }

        for name, body, script, needs_cal in [
            ("resume", resume_cfg, "scripts/train.py", True),
            ("cond_residual", cond_cfg, "scripts/train_cond_residual_zifm.py", True),
            ("dist_ft", dist_cfg, "scripts/finetune_dist_zifm.py", False),
        ]:
            run_path = ROOT / body["run_dir"]
            ckpt = run_path / "checkpoint.pt"
            cfg_path = cell_root / f"{name}_train.yaml"
            cfg_path.write_text(yaml.dump(body))
            if not ckpt.exists():
                print(f"[{cid}] train {name}...", flush=True)
                subprocess.run(
                    [PY, str(ROOT / script), "--config", str(cfg_path)],
                    cwd=str(ROOT),
                    check=True,
                )
            else:
                print(f"[{cid}] skip {name} (checkpoint exists)", flush=True)
            if needs_cal and ckpt.exists() and not (run_path / "gate_calibration.json").exists():
                print(f"[{cid}] fit gate calibration for {name}...", flush=True)
                subprocess.run(
                    [PY, str(ROOT / "scripts/fit_gate_calibration.py"),
                     "--config", str(cfg_path), "--run-dir", str(run_path)],
                    cwd=str(ROOT),
                    check=True,
                )
        print(f"[{cid}] done", flush=True)


if __name__ == "__main__":
    main()

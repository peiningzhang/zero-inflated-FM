#!/usr/bin/env python3
"""MEPS refinement: calibration, large-K eval, resume train, trial compare, plots."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def eval_multisample(cfg_path: Path, run_dir: Path, k: list[int], out_name: str, cal: bool) -> None:
    cmd = [
        PYTHON, "scripts/eval_meps_multisample.py",
        "--config", str(cfg_path),
        "--run-dir", str(run_dir),
        "--k-values", *[str(x) for x in k],
        "--out", str(run_dir / out_name),
    ]
    if cal:
        cmd.append("--use-calibration")
    run(cmd, run_dir / f"log_{out_name.replace('.json', '')}.log")


def main() -> None:
    trials = [
        ("e120_tail20", ROOT / "configs/meps_zifm_best.yaml", ROOT / "runs/sweep_meps/e120_tail20"),
        ("e200_h512_lg15_lc15", ROOT / "configs/meps_rank2.yaml", ROOT / "runs/sweep_meps/e200_h512_lg15_lc15"),
    ]

    for name, cfg_path, run_dir in trials:
        print(f"=== Gate calibration: {name} ===")
        run(
            [PYTHON, "scripts/fit_gate_calibration.py", "--config", str(cfg_path), "--run-dir", str(run_dir)],
            run_dir / "log_fit_calibration.log",
        )

    # Large-K + calibrated eval for best
    best_cfg = ROOT / "configs/meps_zifm_best.yaml"
    best_run = ROOT / "runs/sweep_meps/e120_tail20"
    for k_list, suffix in [([100, 200, 500], "large_k"), ([50, 100], "cal_k")]:
        print(f"=== Eval {suffix} ===")
        eval_multisample(
            best_cfg, best_run, k_list,
            f"multisample_{suffix}.json", cal=(suffix == "cal_k"),
        )
    eval_multisample(best_cfg, best_run, [50, 100, 200], "multisample_uncal.json", cal=False)

    # Resume training from e120_tail20
    resume_run = ROOT / "runs/meps_zifm_resume"
    if not (resume_run / "checkpoint.pt").exists():
        print("=== Resume train ===")
        run([
            PYTHON, "scripts/train_resume.py",
            "--config", str(ROOT / "configs/meps_zifm_resume.yaml"),
            "--init-run-dir", str(best_run),
            "--extra-epochs", "80",
        ], resume_run / "log_train_resume.log")
        run([
            PYTHON, "scripts/fit_gate_calibration.py",
            "--config", str(ROOT / "configs/meps_zifm_resume.yaml"),
            "--run-dir", str(resume_run),
        ], resume_run / "log_fit_calibration.log")
    eval_multisample(
        ROOT / "configs/meps_zifm_resume.yaml", resume_run,
        [50, 100, 200, 500], "multisample_cal.json", cal=True,
    )

    # Compare trials + plots
    print("=== Compare trials ===")
    run([PYTHON, "scripts/compare_meps_trials.py"], ROOT / "runs/compare_trials.log")
    print("=== Plots ===")
    run([PYTHON, "scripts/plot_meps_results.py"], ROOT / "runs/plot_meps.log")
    print("Done.")


if __name__ == "__main__":
    main()

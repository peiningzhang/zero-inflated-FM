#!/usr/bin/env python3
"""Run MEPS ZIFM sweep, rank trials, multi-sample eval top configs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def score_row(row: dict) -> float:
    """Lower is better. Penalize poor zero calibration."""
    z = row.get("gate_zero_mass_error", row.get("zero_mass_error_per_unit", 1.0))
    penalty = 50000.0 if z > 0.02 else 0.0
    return (
        penalty
        + row.get("mean_rmse", 1e9) * 0.5
        + row.get("positive_wasserstein", 0) * 2.0
        + row.get("zero_mass_error_per_unit", 0) * 10000.0
    )


def main() -> None:
    manifest = ROOT / "configs" / "sweep_meps.yaml"
    with open(manifest) as f:
        spec = yaml.safe_load(f)

    sweep_dir = ROOT / "runs" / "sweep_meps"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for trial in spec["trials"]:
        tid = trial["id"]
        cfg = {**spec["base"], **trial}
        cfg["run_dir"] = f"runs/sweep_meps/{tid}"
        cfg_path = sweep_dir / f"{tid}.yaml"
        cfg_path.write_text(yaml.dump(cfg))

        run_dir = ROOT / cfg["run_dir"]
        log_train = sweep_dir / f"train_{tid}.log"
        if not (run_dir / "checkpoint.pt").exists():
            print(f"Training {tid}...")
            run([PYTHON, "scripts/train.py", "--config", str(cfg_path)], log_train)
        else:
            print(f"Skip train {tid} (checkpoint exists)")

        run([PYTHON, "scripts/eval.py", "--config", str(cfg_path), "--run-dir", str(run_dir)],
            sweep_dir / f"eval_{tid}.log")

        run([
            PYTHON, "scripts/eval_meps_multisample.py",
            "--config", str(cfg_path), "--run-dir", str(run_dir),
            "--k-values", "20", "50", "100",
        ], sweep_dir / f"multisample_{tid}.log")

        with open(run_dir / "metrics.json") as f:
            one_shot = json.load(f)
        with open(run_dir / "multisample_metrics.json") as f:
            ms = json.load(f)
        k50 = ms["by_k"].get("50", ms["by_k"][list(ms["by_k"].keys())[0]])

        row = {
            "id": tid,
            "run_dir": cfg["run_dir"],
            **{k: v for k, v in trial.items() if k != "id"},
            **{f"oneshot_{k}": v for k, v in one_shot.items()},
            **{f"ms50_{k}": v for k, v in k50.items()},
        }
        row["score"] = score_row({**one_shot, **k50})
        summary.append(row)

    summary.sort(key=lambda r: r["score"])
    out = sweep_dir / "sweep_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    best = summary[0]
    (sweep_dir / "best_trial.json").write_text(json.dumps(best, indent=2))
    print(f"Best trial: {best['id']} score={best['score']:.2f}")
    print(f"  ms50 mean_rmse={best.get('ms50_mean_rmse')} pos_w={best.get('ms50_positive_wasserstein')}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

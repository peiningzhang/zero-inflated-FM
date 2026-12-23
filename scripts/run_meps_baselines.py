#!/usr/bin/env python3
"""Run classical MEPS expenditure baselines (CPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.meps_models import fit_predict_baselines
from src.data.meps import prepare_meps_arrays


def main() -> None:
    cfg_path = ROOT / "configs" / "meps_baselines.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    data = prepare_meps_arrays(
        seed=int(cfg.get("seed", 42)),
        max_samples=cfg.get("max_samples"),
    )
    results = fit_predict_baselines(data)

    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "baseline_metrics.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

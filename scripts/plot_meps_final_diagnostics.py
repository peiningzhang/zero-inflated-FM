#!/usr/bin/env python3
"""P1 diagnostic figures for MEPS final candidates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.eval.meps_candidate_samplers import CandidateRunner, spec_from_dict
from src.viz.meps_final_plots import (
    build_runtime_table,
    plot_positive_density_log1p,
    plot_positive_qq,
    plot_rmse_vs_k,
    plot_tail_quantile_curves,
    plot_zero_gate_reliability,
)

FIG_DIR = ROOT / "runs/figures/meps_final"
EVAL_JSON = ROOT / "runs/meps_final_eval/final_candidates_eval.json"


def main() -> None:
    import torch

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if not EVAL_JSON.exists():
        print(f"Run eval_meps_final_candidates.py first ({EVAL_JSON} missing)")
        sys.exit(1)

    with open(ROOT / "configs/meps_final_candidates.yaml") as f:
        cfg = yaml.safe_load(f)
    loaded = load_dataset(cfg)
    y_test, x_test = loaded["splits"]["test"][1], loaded["splits"]["test"][0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner = CandidateRunner(ROOT, device)
    specs = [spec_from_dict(ROOT, c) for c in cfg["candidates"]]

    p0_map = {}
    samples_map = {}
    for spec in specs:
        p0_map[spec.name] = runner.gate_p0(spec, x_test)
        samples, _, _, _ = runner.sample(spec, x_test, seed=42, k=200)
        samples_map[spec.name] = samples

    plot_zero_gate_reliability(p0_map, y_test, FIG_DIR / "zero_gate_reliability.png")
    plot_positive_density_log1p(y_test, samples_map, FIG_DIR / "positive_density_log1p.png")

    for spec in specs:
        s = samples_map[spec.name]
        plot_positive_qq(
            y_test,
            s.reshape(-1),
            FIG_DIR / f"positive_qq_{spec.id}.png",
            title=f"QQ — {spec.name}",
        )
        plot_tail_quantile_curves(
            y_test,
            s,
            FIG_DIR / f"tail_quantile_curve_{spec.id}.png",
            title=f"Tail quantiles — {spec.name}",
        )

    plot_rmse_vs_k(EVAL_JSON, FIG_DIR / "rmse_vs_k.png")
    build_runtime_table(EVAL_JSON, ROOT / "runs/meps_final_eval/runtime_nfe_table.md")

    manifest = {"figures": sorted(p.name for p in FIG_DIR.glob("*.png"))}
    (FIG_DIR / "plot_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

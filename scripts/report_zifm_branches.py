#!/usr/bin/env python3
"""Print test metrics for all ZIFM branch runs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNS = [
    ("cond_residual", "runs/branches/cond_residual_meps"),
    ("body_tail_q90", "runs/branches/body_tail_meps"),
    ("body_tail_q95", "runs/branches/body_tail_q95_meps"),
    ("dist_ft", "runs/branches/dist_ft_meps"),
    ("logstd_ref", "runs/meps_zifm_logstd/refinement/test_quantile_match_steps50.json"),
]

KEYS = ["K100_steps20", "K200_steps20", "K500_steps50"]


def load_grid(path: Path) -> dict:
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    return d.get("grid", d.get("by_k", {}))


def main():
    print(f"{'branch':18} {'key':14} {'RMSE':>8} {'MAE':>8} {'zero':>7} {'PosW':>7} {'tail':>7} {'q90':>7} {'q95':>7} {'q99':>7}")
    for name, rel in RUNS:
        p = ROOT / rel
        if name == "logstd_ref":
            grid = {f"K{k}_steps50": v for k, v in load_grid(p).items()}
        else:
            grid = load_grid(p / "branch_eval_test.json")
        for key in KEYS:
            m = grid.get(key)
            if not m:
                continue
            print(
                f"{name:18} {key:14} {m['mean_rmse']:8.0f} {m['mean_mae']:8.0f} "
                f"{m['zero_mass_error_pooled']:7.4f} {m['positive_wasserstein']:7.1f} "
                f"{m.get('positive_tail_quantile_error', 0):7.1f} "
                f"{m.get('pos_q90_err', 0):7.1f} {m.get('pos_q95_err', 0):7.1f} "
                f"{m.get('pos_q99_err', 0):7.1f}"
            )


if __name__ == "__main__":
    main()

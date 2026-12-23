#!/usr/bin/env python3
"""Merge hybrid test sweep + val-selected eval into branch_eval_test.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
hy_dir = ROOT / "runs/branches/hybrid_conservative"
sweep = json.loads((hy_dir / "test_w_sweep.json").read_text())["grid"]
cal = json.loads((hy_dir / "hybrid_calibration.json").read_text())
w_sel = float(cal["w_dist"])

grid = {}
for w_key, m in sweep.items():
    w = float(m["w_dist"])
    grid[f"K200_drawsplit_w{w:.2f}"] = {**m, "blend_mode": "draw_split", "cond_steps": 50, "dist_steps": 20}

# Highlight rows
for w in (0.10, w_sel, 0.40):
    key = f"K200_drawsplit_w{w:.2f}"
    if key not in grid:
        key = f"w{w:.3f}"
        if key in sweep:
            grid[f"K200_drawsplit_w{w:.2f}"] = sweep[key]

out = {
    "branch": "hybrid_conservative",
    "blend_mode": "draw_split",
    "cond_steps": 50,
    "dist_steps": 20,
    "w_dist_val": w_sel,
    "selection_rule": cal["selection_rule"],
    "grid": grid,
}
(hy_dir / "branch_eval_test.json").write_text(json.dumps(out, indent=2, default=float))
print(f"Wrote {hy_dir / 'branch_eval_test.json'} with {len(grid)} keys; val w={w_sel}")

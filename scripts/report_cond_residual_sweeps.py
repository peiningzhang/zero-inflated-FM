#!/usr/bin/env python3
"""Print cond_residual base vs tail_ft K/steps sweeps."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_KEY_RE = re.compile(r"^K(\d+)_steps(\d+)$")


def _sort_key(key: str) -> tuple[int, int]:
    m = _KEY_RE.match(key)
    if not m:
        warnings.warn(f"Skipping unrecognized sweep key: {key!r}")
        return (10**9, 10**9)
    return int(m.group(1)), int(m.group(2))

RUNS = [
    ("base", "runs/branches/cond_residual_meps/sweep_k_steps.json"),
    ("tail_ft", "runs/branches/cond_residual_tail_ft/sweep_k_steps.json"),
]


def main() -> None:
    print(f"{'run':8} {'key':16} {'RMSE':>8} {'MAE':>8} {'zero':>7} {'PosW':>7} {'tail':>7} {'q99':>7}")
    for name, rel in RUNS:
        p = ROOT / rel
        if not p.exists():
            print(f"{name}: (missing {rel})")
            continue
        d = json.loads(p.read_text())
        rscale = d.get("r_tail_scale", 1.0)
        for key in sorted(d.get("grid", {}).keys(), key=_sort_key):
            m = d["grid"][key]
            print(
                f"{name:8} {key:16} {m['mean_rmse']:8.0f} {m['mean_mae']:8.0f} "
                f"{m['zero_mass_error_pooled']:7.4f} {m['positive_wasserstein']:7.1f} "
                f"{m.get('positive_tail_quantile_error', 0):7.1f} "
                f"{m.get('pos_q99_err', 0):7.1f}  r_scale={rscale}"
            )


if __name__ == "__main__":
    main()

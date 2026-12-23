#!/usr/bin/env python3
"""Print comparison table for logstd baseline vs target refinements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_block(path: Path, k: int) -> dict | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return d.get("by_k", {}).get(str(k), d if "mean_rmse" in d else None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("runs/meps_zifm_logstd"))
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    run = ROOT / args.run_dir
    k = args.k
    rows = []

    base = load_block(run / "multisample_cal_by_k.json", k)
    if base:
        rows.append(("baseline+cal", base))

    ref_dir = run / "refinement"
    for name in ("affine", "piecewise_affine", "quantile_match"):
        p = ref_dir / f"test_{name}_steps50.json"
        b = load_block(p, k)
        if b:
            rows.append((name, b))

    print(f"=== logstd test K={k} (gate cal) ===")
    print(f"{'method':22} {'RMSE':>8} {'MAE':>8} {'zero':>8} {'PosW':>8} {'tail':>8}")
    for name, m in rows:
        print(
            f"{name:22} {m['mean_rmse']:8.0f} {m['mean_mae']:8.0f} "
            f"{m['zero_mass_error_pooled']:8.4f} {m['positive_wasserstein']:8.1f} "
            f"{m['positive_tail_quantile_error']:8.1f}"
        )


if __name__ == "__main__":
    main()

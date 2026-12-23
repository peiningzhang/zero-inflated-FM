#!/usr/bin/env python3
"""Compare MEPS ZIFM trials (rank-1 vs rank-2) with optional calibration / large K."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TWEEDIE_RMSE = 23609.67

TRIALS = [
    {
        "id": "e120_tail20",
        "run_dir": ROOT / "runs/sweep_meps/e120_tail20",
        "metrics_files": [
            ("K50_uncal", "multisample_metrics.json", "50"),
            ("K100_uncal", "multisample_metrics.json", "100"),
            ("K200_large", "multisample_large_k.json", "200"),
            ("K50_cal", "multisample_cal_k.json", "50"),
        ],
    },
    {
        "id": "e200_h512_lg15_lc15",
        "run_dir": ROOT / "runs/sweep_meps/e200_h512_lg15_lc15",
        "metrics_files": [
            ("K50_uncal", "multisample_metrics.json", "50"),
            ("K100_uncal", "multisample_metrics.json", "100"),
            ("K50_cal", "multisample_cal_k.json", "50"),
        ],
    },
    {
        "id": "meps_zifm_resume",
        "run_dir": ROOT / "runs/meps_zifm_resume",
        "metrics_files": [
            ("K100_cal", "multisample_cal.json", "100"),
            ("K200_cal", "multisample_cal.json", "200"),
            ("K500_cal", "multisample_cal.json", "500"),
        ],
    },
]


def load_k_metric(run_dir: Path, fname: str, k: str) -> dict | None:
    path = run_dir / fname
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data.get("by_k", {}).get(k)


def main() -> None:
    rows = []
    for trial in TRIALS:
        for label, fname, k in trial["metrics_files"]:
            m = load_k_metric(trial["run_dir"], fname, k)
            if m is None:
                continue
            rows.append({
                "trial": trial["id"],
                "eval": label,
                "K": int(k),
                "mean_rmse": m["mean_rmse"],
                "mean_mae": m["mean_mae"],
                "delta_rmse_vs_tweedie": m["mean_rmse"] - TWEEDIE_RMSE,
                "zero_per_unit": m["zero_mass_error_per_unit"],
                "gate_brier": m["gate_brier"],
                "pos_wasserstein": m["positive_wasserstein"],
                "pos_tail_q": m["positive_tail_quantile_error"],
            })

    out = ROOT / "runs/meps_trial_comparison.json"
    out.write_text(json.dumps(rows, indent=2))

    print(f"{'trial':<22} {'eval':<14} {'K':>4} {'mean_rmse':>10} {'Δ tweedie':>10} "
          f"{'zero_u':>8} {'pos_w':>8}")
    print("-" * 85)
    for r in rows:
        print(
            f"{r['trial']:<22} {r['eval']:<14} {r['K']:>4} "
            f"{r['mean_rmse']:>10.0f} {r['delta_rmse_vs_tweedie']:>+10.0f} "
            f"{r['zero_per_unit']:>8.4f} {r['pos_wasserstein']:>8.0f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

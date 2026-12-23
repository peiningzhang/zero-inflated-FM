#!/usr/bin/env python3
"""K=100 comparison table: ZI-TabCascade candidates vs ZIFM resume."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRIMARY_K = "100"
MAIN_METRICS = [
    "mean_rmse",
    "mean_mae",
    "zero_mass_error_pooled",
    "subgroup_zero_mass_error",
    "positive_wasserstein",
    "positive_tail_quantile_error",
    "zero_brier_per_unit",
    "zero_mass_error_per_unit",
    "total_sampling_sec",
    "nfe_per_draw",
]

TRIALS = [
    ("s2_shared_mlp (prev best)", "runs/zi_tabcascade/s2_shared_mlp"),
    ("s2_light_w", "runs/zi_tabcascade/s2_light_w"),
    ("s2_dual_tail", "runs/zi_tabcascade/s2_dual_tail"),
    ("s2_light_dual_cal", "runs/zi_tabcascade/s2_light_dual_cal"),
    ("ZIFM resume (cal)", "runs/meps_zifm_resume"),
]


def load_k100(run_dir: Path) -> dict | None:
    for name in ("metrics_k100.json", "multisample_by_k.json", "multisample_cal.json"):
        p = run_dir / name
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        if "by_k" in data:
            return data["by_k"].get(PRIMARY_K)
        if name == "metrics_k100.json":
            return data
        if PRIMARY_K in str(data.get("K", "")):
            return data
    return None


def main() -> None:
    rows = []
    for label, rel in TRIALS:
        m = load_k100(ROOT / rel)
        if m is None and label.startswith("ZIFM"):
            cal = json.loads((ROOT / rel / "multisample_cal.json").read_text())
            m = cal["by_k"][PRIMARY_K]
        if m is None:
            continue
        row = {"model": label, "K": 100}
        for k in MAIN_METRICS:
            row[k] = m.get(k) if m.get(k) is not None else float("nan")
        rows.append(row)

    out = ROOT / "runs/zi_tabcascade/k100_comparison.json"
    out.write_text(json.dumps(rows, indent=2))

    hdr = f"{'Model':<24} {'RMSE':>7} {'MAE':>7} {'ZeroP':>7} {'ZeroSG':>7} {'PosW':>7} {'TailQ':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        def _f(key, fmt):
            v = r.get(key)
            if v is None or (isinstance(v, float) and v != v):
                return "    nan"
            return format(v, fmt)
        print(
            f"{r['model']:<24} {_f('mean_rmse', '.0f')} "
            f"{_f('mean_mae', '.0f')} {_f('zero_mass_error_pooled', '.4f')} "
            f"{_f('subgroup_zero_mass_error', '.4f')} "
            f"{_f('positive_wasserstein', '.1f')} "
            f"{_f('positive_tail_quantile_error', '.1f')}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

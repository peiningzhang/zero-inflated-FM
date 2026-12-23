#!/usr/bin/env python3
"""Comparison table at fixed K (default 100) with full primary metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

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
    ("s2_shared_mlp", "runs/zi_tabcascade/s2_shared_mlp"),
    ("s2_dual_tail", "runs/zi_tabcascade/s2_dual_tail"),
    ("s2_light_dual_cal", "runs/zi_tabcascade/s2_light_dual_cal"),
    ("s2_dual_tail_hybrid", "runs/zi_tabcascade/s2_dual_tail_hybrid"),
    ("meps_1b_2bin (CFM)", "runs/zi_tabcascade/meps_1b_2bin"),
    ("ZIFM-FM-2bin", "runs/zi_tabcascade/zifm_fm_2bin"),
    ("ZIFM-FM-control", "runs/zi_tabcascade/zifm_fm_control_2bin"),
    ("ZIFM gate+FM control", "runs/zi_tabcascade/zifm_gate_control_2bin"),
    ("ZIFM gate dual-tail", "runs/zi_tabcascade/zifm_gate_dualtail_eval"),
    ("ZIFM-FM-dualtail", "runs/zi_tabcascade/zifm_fm_dualtail"),
    ("residual_meps (A)", "runs/zi_tabcascade/residual_meps"),
    ("ZIFM resume (cal)", "runs/meps_zifm_resume"),
]


def load_at_k(run_dir: Path, k: str) -> dict | None:
    p = run_dir / f"metrics_k{k}.json"
    if p.exists():
        return json.loads(p.read_text())
    by_k = run_dir / "multisample_by_k.json"
    if by_k.exists():
        data = json.loads(by_k.read_text())
        return data.get("by_k", {}).get(k)
    if k == "100" and (run_dir / "multisample_cal.json").exists():
        data = json.loads((run_dir / "multisample_cal.json").read_text())
        return data.get("by_k", {}).get(k)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    k = str(args.k)

    rows = []
    for label, rel in TRIALS:
        m = load_at_k(ROOT / rel, k)
        if m is None:
            continue
        row = {"model": label, "K": int(k)}
        for key in MAIN_METRICS:
            row[key] = m.get(key)
        rows.append(row)

    # Blend-only residual variant (B): choose best alpha by positive Wasserstein.
    blend_path = ROOT / "runs/zi_tabcascade/residual_meps/residual_eval_blend.json"
    if blend_path.exists():
        data = json.loads(blend_path.read_text())
        best = None
        best_alpha = None
        for tag, obj in data.get("by_alpha", {}).items():
            m = obj.get("by_k", {}).get(k)
            if m is None:
                continue
            if best is None or m.get("positive_wasserstein", 1e18) < best.get("positive_wasserstein", 1e18):
                best = m
                best_alpha = tag
        if best is not None:
            row = {"model": f"residual_blend (B) [{best_alpha}]", "K": int(k)}
            for key in MAIN_METRICS:
                row[key] = best.get(key)
            rows.append(row)

    out = ROOT / "runs/zi_tabcascade" / f"k{k}_comparison.json"
    out.write_text(json.dumps(rows, indent=2))

    hdr = f"{'Model':<22} {'RMSE':>7} {'MAE':>7} {'ZeroP':>7} {'ZeroSG':>7} {'PosW':>7} {'TailQ':>7}"
    print(f"=== K={k} ===")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        def _f(key, fmt):
            v = r.get(key)
            if v is None or (isinstance(v, float) and v != v):
                return "    nan"
            return format(v, fmt)

        print(
            f"{r['model']:<22} {_f('mean_rmse', '.0f')} {_f('mean_mae', '.0f')} "
            f"{_f('zero_mass_error_pooled', '.4f')} {_f('subgroup_zero_mass_error', '.4f')} "
            f"{_f('positive_wasserstein', '.1f')} {_f('positive_tail_quantile_error', '.1f')}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

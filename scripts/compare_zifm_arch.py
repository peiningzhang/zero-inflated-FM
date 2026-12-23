#!/usr/bin/env python3
"""Compare ZIFM architecture ablations @ fixed K."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRIALS = [
    ("meps_zifm_resume (ref)", "runs/meps_zifm_resume"),
    ("ZIFM enc", "runs/zifm_arch/enc_meps"),
    ("ZIFM deep", "runs/zifm_arch/deep_meps"),
    ("ZIFM dual", "runs/zifm_arch/dual_meps"),
]

METRICS = [
    "mean_rmse",
    "mean_mae",
    "zero_mass_error_pooled",
    "positive_wasserstein",
    "positive_tail_quantile_error",
]


def load_k(run_dir: Path, k: int, calibrated: bool) -> dict | None:
    if calibrated:
        p = run_dir / f"multisample_cal_k{k}.json"
        if p.exists():
            data = json.loads(p.read_text())
            return data.get("by_k", {}).get(str(k))
        for name in ("multisample_cal_by_k.json", "multisample_cal.json"):
            p = run_dir / name
            if p.exists():
                data = json.loads(p.read_text())
                m = data.get("by_k", {}).get(str(k))
                if m:
                    return m
    p = run_dir / f"metrics_k{k}.json"
    if p.exists():
        return json.loads(p.read_text())
    p = run_dir / "multisample_by_k.json"
    if p.exists():
        data = json.loads(p.read_text())
        return data.get("by_k", {}).get(str(k))
    p = run_dir / ("multisample_cal_by_k.json" if calibrated else "multisample_by_k.json")
    if p.exists():
        data = json.loads(p.read_text())
        return data.get("by_k", {}).get(str(k))
    p = run_dir / "multisample_metrics.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    k = args.k

    print(f"=== ZIFM arch comparison K={k} {'(cal)' if args.calibrated else ''} ===")
    hdr = f"{'Model':22} {'RMSE':>8} {'ZeroP':>8} {'PosW':>8} {'TailQ':>8} {'arch':>8}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for name, rel in TRIALS:
        run_dir = ROOT / rel
        m = load_k(run_dir, k, args.calibrated)
        if m is None:
            print(f"{name:22}  (no metrics)")
            continue
        arch = m.get("zifm_arch", "-")
        print(
            f"{name:22} {m.get('mean_rmse', float('nan')):8.0f} "
            f"{m.get('zero_mass_error_pooled', float('nan')):8.4f} "
            f"{m.get('positive_wasserstein', float('nan')):8.1f} "
            f"{m.get('positive_tail_quantile_error', float('nan')):8.1f} {arch:>8}"
        )
        rows.append({"model": name, "run_dir": rel, **{x: m.get(x) for x in METRICS}, "zifm_arch": arch})

    out = ROOT / "runs/zifm_arch" / f"comparison_k{k}{'_cal' if args.calibrated else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

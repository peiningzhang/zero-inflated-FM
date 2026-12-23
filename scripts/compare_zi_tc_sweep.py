#!/usr/bin/env python3
"""Compare ZI-TabCascade sweep trials vs ZIFM on same K protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRIALS = [
    ("ZI-TC meps_1a (legacy)", "runs/zi_tabcascade/meps_1a/multisample_by_k.json"),
    ("ZI-TC meps_1b (legacy)", "runs/zi_tabcascade/meps_1b/multisample_by_k.json"),
    ("ZI-TC meps_2 (legacy)", "runs/zi_tabcascade/meps_2/multisample_by_k.json"),
    ("ZI-TC s2_shared_mlp", "runs/zi_tabcascade/s2_shared_mlp/multisample_by_k.json"),
    ("ZI-TC s2_shared_tail", "runs/zi_tabcascade/s2_shared_tail/multisample_by_k.json"),
    ("ZI-TC s2_shared_tail_cal", "runs/zi_tabcascade/s2_shared_tail_cal/multisample_by_k.json"),
    ("ZI-TC s1b_shared_tail", "runs/zi_tabcascade/s1b_shared_tail/multisample_by_k.json"),
    ("ZIFM resume (cal)", "runs/meps_zifm_resume/multisample_cal.json"),
    ("ZIFM e120_tail20", "runs/sweep_meps/e120_tail20/multisample_metrics.json"),
]


def load_by_k(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if "by_k" in data:
        return data["by_k"]
    return {"50": data}


def main() -> None:
    rows = []
    for name, rel in TRIALS:
        by_k = load_by_k(ROOT / rel)
        for k, m in sorted(by_k.items(), key=lambda x: int(x[0])):
            rows.append(
                {
                    "model": name,
                    "K": int(k),
                    "mean_rmse": m.get("mean_rmse"),
                    "positive_wasserstein": m.get("positive_wasserstein"),
                    "positive_tail_quantile_error": m.get("positive_tail_quantile_error"),
                    "zero_mass_error_pooled": m.get("zero_mass_error_pooled"),
                }
            )

    out = ROOT / "runs/zi_tabcascade/sweep_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))

    print(f"{'Model':<28} {'K':>4} {'RMSE':>8} {'PosW':>8} {'TailQ':>8} {'ZeroP':>8}")
    print("-" * 72)
    for r in rows:
        print(
            f"{r['model']:<28} {r['K']:>4} "
            f"{r['mean_rmse']:>8.0f} {r['positive_wasserstein']:>8.1f} "
            f"{r['positive_tail_quantile_error']:>8.1f} {r['zero_mass_error_pooled']:>8.4f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

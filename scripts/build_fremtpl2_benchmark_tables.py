#!/usr/bin/env python3
"""Build the freMTPL2 policy aggregate benchmark summary."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "fremtpl2_final_eval"


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def scalar(block: dict, key: str) -> float:
    value = block.get(key)
    if isinstance(value, dict):
        return float(value.get("mean", float("nan")))
    return float(value) if value is not None else float("nan")


def main() -> None:
    baseline = load(ROOT / "runs/fremtpl2_baselines/baseline_unified_eval.json")
    generative = load(OUT / "final_candidates_eval.json")
    lines = [
        "# freMTPL2 policy aggregate claim amount benchmark",
        "",
        "Target is total `ClaimAmount` summed by `IDpol`, including zero-claim policies.",
        "`ClaimNb` and `IDpol` are excluded from predictors; `Exposure` is retained.",
        "",
        "| Model | Family | RMSE | MAE | CRPS | Zero err | Pos.W | Tail q | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in baseline.get("baselines", []):
        m = row.get("metrics_after_calibration", row.get("metrics", {}))
        lines.append(
            f"| {row.get('name', row.get('id'))} | baseline | "
            f"{m.get('mean_rmse', float('nan')):.2f} | {m.get('mean_mae', float('nan')):.2f} | "
            f"{m.get('sample_crps', float('nan')):.2f} | {m.get('zero_mass_error_pooled', float('nan')):.4f} | "
            f"{m.get('positive_wasserstein', float('nan')):.2f} | "
            f"{m.get('positive_tail_quantile_error', float('nan')):.2f} | "
            f"{m.get('gate_roc_auc', float('nan')):.4f} |"
        )
    for row in generative.get("candidates", []):
        a = row.get("across_seed_test", {})
        lines.append(
            f"| {row.get('name', row.get('id'))} | generative | "
            f"{scalar(a, 'mean_rmse'):.2f} | {scalar(a, 'mean_mae'):.2f} | "
            f"{scalar(a, 'sample_crps'):.2f} | {scalar(a, 'zero_mass_error_pooled'):.4f} | "
            f"{scalar(a, 'positive_wasserstein'):.2f} | "
            f"{scalar(a, 'positive_tail_quantile_error'):.2f} | "
            f"{scalar(a, 'gate_roc_auc'):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Protocol",
            "",
            "- Split: 70/15/15, seed 42.",
            "- Main evaluation: K=200 conditional draws.",
            "- Hybrid w=0.40 is transferred from MEPS for this first benchmark; it is not selected on freMTPL2 test data.",
        ]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fremtpl2_benchmark_summary.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

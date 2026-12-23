#!/usr/bin/env python3
"""NMES secondary benchmark tables (MEPS remains primary)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "runs/nmes_final_eval"


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _scalar(block: dict, key: str) -> float:
    val = block.get(key)
    if isinstance(val, dict):
        return float(val.get("mean", float("nan")))
    if val is None:
        return float("nan")
    return float(val)


def _metrics_block(c: dict) -> dict:
    agg = c.get("across_seed_test", {})
    if agg:
        return {
            "mean_rmse": _scalar(agg, "mean_rmse"),
            "mean_mae": _scalar(agg, "mean_mae"),
            "sample_crps": _scalar(agg, "sample_crps"),
            "zero_mass_error_pooled": _scalar(agg, "zero_mass_error_pooled"),
            "positive_wasserstein": _scalar(agg, "positive_wasserstein"),
            "gate_roc_auc": _scalar(agg, "gate_roc_auc"),
        }
    if "aggregate" in c:
        return c["aggregate"]
    per_seed = c.get("per_seed_test", [])
    if per_seed:
        return per_seed[0]
    return {}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = _load(ROOT / "runs/nmes_baselines/baseline_unified_eval.json")
    generative = _load(OUT / "final_candidates_eval.json")

    lines = [
        "# NMES 1988 benchmark (secondary dataset)",
        "",
        "MEPS remains the **primary** dollar-scale healthcare expenditure benchmark.",
        "NMES physician visits (n≈4406, ~15% zeros) supports a **generalized** zero-inflated",
        "story on semicontinuous healthcare utilization with the same eval protocol.",
        "",
        "## Unified metrics (test, K=200)",
        "",
        "| Model | Family | RMSE | MAE | CRPS | Zero err | Pos.W | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for b in baseline.get("baselines", []):
        m = b.get("metrics_after_calibration", b.get("metrics", {}))
        before = b.get("metrics_before_calibration", {}).get("zero_mass_error_pooled")
        after = m.get("zero_mass_error_pooled", float("nan"))
        name = b.get("name", b.get("id", "?"))
        if before is not None:
            name = f"{name} (zero {before:.3f}→{after:.3f})"
        lines.append(
            f"| {name} | baseline | "
            f"{m.get('mean_rmse', float('nan')):.3f} | "
            f"{m.get('mean_mae', float('nan')):.3f} | "
            f"{m.get('sample_crps', float('nan')):.3f} | "
            f"{after:.4f} | "
            f"{m.get('positive_wasserstein', float('nan')):.3f} | "
            f"{m.get('gate_roc_auc', float('nan')):.4f} |"
        )

    for c in generative.get("candidates", []):
        m = _metrics_block(c)
        lines.append(
            f"| {c.get('name', c.get('id', '?'))} | generative | "
            f"{m.get('mean_rmse', float('nan')):.3f} | "
            f"{m.get('mean_mae', float('nan')):.3f} | "
            f"{m.get('sample_crps', float('nan')):.3f} | "
            f"{m.get('zero_mass_error_pooled', float('nan')):.4f} | "
            f"{m.get('positive_wasserstein', float('nan')):.3f} | "
            f"{m.get('gate_roc_auc', float('nan')):.4f} |"
        )

    lines.extend([
        "",
        "## Framing",
        "",
        "- **hybrid**: best generative RMSE / MAE / CRPS on NMES when available",
        "- **dist_ft**: positive distribution / tail",
        "- **Classical two-part**: strong point baselines; gate calibration required",
        "- **No single model dominates all metrics**",
        "",
        "## Artifacts",
        "",
        "- `runs/nmes_baselines/baseline_unified_eval.json`",
        "- `runs/nmes_final_eval/final_candidates_eval.json`",
        "- `src/data/nmes.py`",
    ])

    out_path = OUT / "nmes_benchmark_summary.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

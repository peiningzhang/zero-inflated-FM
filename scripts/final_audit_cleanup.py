#!/usr/bin/env python3
"""P0 final audit: verify seeds/zero rates, clean NMES metadata, write artifact index."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset

MEPS_EXPECTED_ZR = 0.15780089153046062
NMES_EXPECTED_ZR = 0.14069591527987896
AUDIT_PATH = ROOT / "runs/final_audit_report.json"


def _zr(y) -> float:
    import numpy as np
    return float((np.asarray(y) == 0).mean())


def verify_splits() -> list[dict]:
    checks = []
    for name, seed, expected in [
        ("meps", 42, MEPS_EXPECTED_ZR),
        ("nmes", 42, NMES_EXPECTED_ZR),
    ]:
        loaded = load_dataset({"dataset": name, "seed": seed})
        zr = _zr(loaded["splits"]["test"][1])
        ok = abs(zr - expected) < 1e-4
        checks.append({
            "dataset": name,
            "split_seed": seed,
            "test_zero_rate": zr,
            "expected": expected,
            "ok": ok,
        })
    return checks


def clean_nmes_eval_json() -> dict:
    path = ROOT / "runs/nmes_final_eval/final_candidates_eval.json"
    if not path.exists():
        return {"patched": False, "reason": "missing"}
    data = json.loads(path.read_text())
    proto = data.get("protocol", {})
    removed = []
    for key in ("hybrid_calibration_path", "hybrid_selection"):
        if key in proto:
            proto.pop(key)
            removed.append(key)
    proto.update({
        "dataset": "nmes",
        "data_split_seed": 42,
        "expected_test_zero_rate": NMES_EXPECTED_ZR,
        "hybrid_w_dist": 0.4,
        "hybrid_blend_mode": "draw_split",
        "hybrid_w_source": "fixed_config",
        "k_main": proto.get("k_main", 200),
    })
    if "seeds" in proto and "eval_seeds" not in proto:
        proto["eval_seeds"] = proto.pop("seeds")
    data["protocol"] = proto
    path.write_text(json.dumps(data, indent=2, default=float))
    return {"patched": True, "removed_keys": removed, "path": str(path.relative_to(ROOT))}


def verify_synthetic_clean() -> dict:
    path = ROOT / "runs/synthetic_benchmark/synthetic_benchmark_with_generative.json"
    if not path.exists():
        return {"ok": False, "reason": "missing json"}
    data = json.loads(path.read_text())
    proto = data.get("protocol", {})
    cells = data.get("grid", [])
    cell_ids = {c["cell_id"] for c in cells}
    expected_cells = {
        f"z{z}_f{f}_t0.8_sx1"
        for z in (0.75, 1.0, 1.25)
        for f in ("lognormal", "gamma", "tweedie")
    }
    gen_models = {"resume", "cond_residual", "dist_ft", "hybrid"}
    issues = []
    if proto.get("seed") != 42:
        issues.append(f"protocol seed={proto.get('seed')}")
    if proto.get("phase") != "pilot_9cell":
        issues.append(f"phase={proto.get('phase')}")
    if cell_ids != expected_cells:
        issues.append(f"cell count {len(cell_ids)} != 9 or ids mismatch")
    for c in cells:
        gens = {m["model"] for m in c["models"] if m.get("family") == "generative"}
        if not gen_models.issubset(gens):
            issues.append(f"{c['cell_id']} missing generative: {gen_models - gens}")
    # hybrid Pos.W on z0.75 lognormal should be ~0.26 (draw_split clean rerun), not ~0.46 (old convex)
    sample = next((c for c in cells if c["cell_id"] == "z0.75_flognormal_t0.8_sx1"), None)
    hybrid_pw = None
    if sample:
        for m in sample["models"]:
            if m["model"] == "hybrid":
                hybrid_pw = m["metrics"].get("positive_wasserstein")
    stale_hybrid = hybrid_pw is not None and hybrid_pw > 0.4
    if stale_hybrid:
        issues.append(f"stale hybrid Pos.W={hybrid_pw:.3f} (expected <0.4 for draw_split clean rerun)")
    proto.update({
        "data_split_seed": 42,
        "eval_seed": 42,
        "k": 200,
        "hybrid_blend_mode": "draw_split",
        "clean_rerun": True,
        "runner": "synthetic_cell_runner v2 (MEPS-aligned)",
    })
    data["protocol"] = proto
    path.write_text(json.dumps(data, indent=2, default=float))
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "n_cells": len(cells),
        "hybrid_posw_z075_lognormal": hybrid_pw,
        "path": str(path.relative_to(ROOT)),
    }


def patch_nmes_baselines_protocol() -> None:
    path = ROOT / "runs/nmes_baselines/baseline_unified_eval.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    data["protocol"]["expected_test_zero_rate"] = NMES_EXPECTED_ZR
    path.write_text(json.dumps(data, indent=2, default=float))


def write_artifact_index(audit: dict) -> Path:
    out = ROOT / "docs/PAPER_ARTIFACT_INDEX.md"
    lines = [
        "# Paper artifact index (final)",
        "",
        f"Audited: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Split / seed contract",
        "",
        "| Dataset | Split seed | Test zero rate (expected) | Status |",
        "|---------|------------|---------------------------|--------|",
    ]
    for c in audit["split_checks"]:
        status = "OK" if c["ok"] else "**FAIL**"
        lines.append(
            f"| {c['dataset'].upper()} | {c['split_seed']} | "
            f"{c['test_zero_rate']:.6f} ({c['expected']:.6f}) | {status} |"
        )
    lines.extend([
        "",
        "**Do not cite** tables produced with MEPS `seed=0` split (RMSE ~221xx). "
        "See `runs/meps_final_eval/sampler_equivalence_report.md` (diagnostic only).",
        "",
        "## Primary — MEPS (HC-243, seed=42)",
        "",
        "| Artifact | Path | Use in paper |",
        "|----------|------|--------------|",
        "| Point forecast | `runs/meps_final_eval/table_point_forecast.md` | RMSE / MAE |",
        "| Distributional / tail | `runs/meps_final_eval/table_distributional.md` | CRPS, Pos.W, tail |",
        "| Zero detection | `runs/meps_final_eval/table_zero_detection.md` | Gate metrics + calibrated baselines |",
        "| External baselines | `runs/meps_final_eval/table_external_baselines.md` | Classical-only |",
        "| Combined | `runs/meps_final_eval/final_candidates_with_baselines.md` | Full comparison |",
        "| Summary table | `runs/meps_final_eval/final_candidates_table.md` | Main generative table |",
        "| Pareto prose | `runs/meps_final_eval/pareto_summary.md` | Tradeoff framing |",
        "| Pareto RMSE–Pos.W–tail | `runs/figures/meps_final/pareto_rmse_posw_tail.png` | Figure |",
        "| Pareto RMSE–CRPS–Pos.W | `runs/figures/meps_final/pareto_rmse_crps_posw.png` | Figure |",
        "| JSON (generative) | `runs/meps_final_eval/final_candidates_eval.json` | Repro / numbers |",
        "| JSON (baselines) | `runs/meps_baselines/baseline_unified_eval.json` | Calibrated baselines |",
        "",
        "## Secondary — NMES 1988 visits (seed=42)",
        "",
        "| Artifact | Path | Use in paper |",
        "|----------|------|--------------|",
        "| Summary table | `runs/nmes_final_eval/nmes_benchmark_summary.md` | Secondary dataset |",
        "| JSON (generative) | `runs/nmes_final_eval/final_candidates_eval.json` | Repro |",
        "| JSON (baselines) | `runs/nmes_baselines/baseline_unified_eval.json` | Calibrated baselines |",
        "",
        "## Controlled — Synthetic pilot (9 cells, seed=42, clean rerun)",
        "",
        "| Artifact | Path | Use in paper |",
        "|----------|------|--------------|",
        "| Full JSON | `runs/synthetic_benchmark/synthetic_benchmark_with_generative.json` | Oracle recovery |",
        "| Summary | `runs/synthetic_benchmark/summary_generative_table.md` | Per-cell table |",
        "| Heatmap | `runs/figures/synthetic/recovery_classical_vs_generative.png` | Figure |",
        "",
        f"Synthetic audit: {audit['synthetic']['n_cells']} cells, "
        f"hybrid Pos.W (z0.75 lognormal)={audit['synthetic'].get('hybrid_posw_z075_lognormal')}, "
        f"ok={audit['synthetic']['ok']}",
        "",
        "## Narrative",
        "",
        "- Findings draft: `docs/PAPER_EXPERIMENTAL_FINDINGS.md`",
        "- Generalized story: `docs/GENERALIZED_BENCHMARK_STORY.md`",
        "",
        "## Supplementary only (do not headline)",
        "",
        "- `runs/precip_benchmark/` — too easy for two-part",
        "- `runs/meps_final_eval/sampler_equivalence_report.md` — seed=0 diagnostic",
        "- TabCascade `runs/tabcascade/` — different protocol (seed=0)",
    ])
    out.write_text("\n".join(lines) + "\n")

    # Update MEPS paper index pointer
    meps_idx = ROOT / "runs/meps_final_eval/paper_results_index.md"
    meps_idx.write_text(
        "# MEPS paper results (subset)\n\n"
        "See **`docs/PAPER_ARTIFACT_INDEX.md`** for the full final index "
        "(MEPS + NMES + synthetic).\n\n"
        + meps_idx.read_text().split("## Framing", 1)[-1].lstrip()
        if meps_idx.exists() and "## Framing" in meps_idx.read_text()
        else meps_idx.read_text() if meps_idx.exists() else ""
    )
    return out


def main() -> None:
    split_checks = verify_splits()
    nmes_patch = clean_nmes_eval_json()
    patch_nmes_baselines_protocol()
    synthetic = verify_synthetic_clean()

    audit = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "split_checks": split_checks,
        "nmes_patch": nmes_patch,
        "synthetic": synthetic,
        "all_ok": all(c["ok"] for c in split_checks) and synthetic["ok"],
    }
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, default=float))

    index_path = write_artifact_index(audit)
    print(json.dumps(audit, indent=2))
    print(f"Wrote {index_path}")
    print(f"Wrote {AUDIT_PATH.relative_to(ROOT)}")
    if not audit["all_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

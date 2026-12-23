#!/usr/bin/env python3
"""Write hybrid protocol audit JSON (val-only w selection, fixed test config)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    cal_path = ROOT / "runs/branches/hybrid_conservative/hybrid_calibration.json"
    cfg_path = ROOT / "configs/meps_final_candidates.yaml"
    eval_path = ROOT / "runs/meps_final_eval/final_candidates_eval.json"

    cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}

    audit = {
        "w_dist_selected": float(cal.get("w_dist", cfg.get("hybrid", {}).get("w_dist", 0.4))),
        "selection_rule": cal.get("selection_rule"),
        "selection_data_split": "validation",
        "test_used_for_w_selection": False,
        "test_used_for_f1_threshold": False,
        "f1_threshold_split": "validation",
        "max_w_dist": cal.get("hybrid_config", {}).get("max_w_dist"),
        "val_grid_size": len(cal.get("val_grid", [])),
        "val_w_grid": [r.get("w_dist") for r in cal.get("val_grid", []) if "w_dist" in r],
        "fixed_test_config": {
            "K": 200,
            "cond_steps": 50,
            "dist_steps": 20,
            "blend_mode": "draw_split",
            "w_dist": 0.4,
            "seeds": cfg.get("seeds", [42, 142, 242, 342, 442]),
            "zero_gate": "cond_residual gate + cond_residual gate_calibration.json",
            "positive_paths": "draw_split: last round(w_dist*K) draws from dist_ft FM, rest cond_residual FM",
        },
        "implementation_refs": {
            "draw_split": "src/zifm/hybrid_conservative.py::blend_cached_samples (mode=draw_split)",
            "shared_gate": "src/zifm/hybrid_conservative.py::sample_hybrid_positive_cache uses cond gate p0",
            "w_selection": "scripts/fit_hybrid_conservative.py on validation only",
        },
        "calibration_source": str(cal_path.relative_to(ROOT)),
        "notes": [
            "hybrid and cond_residual gate metrics should match (same p0); positive metrics differ.",
            "p0_pred_sample is diagnostic only in unified eval.",
        ],
    }
    if eval_path.exists():
        ev = json.loads(eval_path.read_text())
        audit["eval_protocol"] = ev.get("protocol")

    out_dir = ROOT / "runs/meps_final_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hybrid_protocol_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    print(f"Wrote {out_dir / 'hybrid_protocol_audit.json'}")


if __name__ == "__main__":
    main()

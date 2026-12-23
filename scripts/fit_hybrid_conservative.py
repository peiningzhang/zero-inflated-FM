#!/usr/bin/env python3
"""Validation grid for conservative cond_residual + dist_ft sample hybrid."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.metrics.branch_metrics import eval_branch_metrics
from src.zifm.hybrid_conservative import (
    HybridConservativeConfig,
    blend_cached_samples,
    load_hybrid_models,
    pick_w_dist,
    sample_hybrid_positive_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/branches/hybrid_conservative_meps.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/branches/hybrid_conservative"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    hcfg = HybridConservativeConfig(**{k: v for k, v in cfg.items() if k in HybridConservativeConfig.__dataclass_fields__})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    y_val, x_val = loaded["splits"]["val"][1], loaded["splits"]["val"][0]
    x_t = torch.from_numpy(x_val).to(device)

    cond_cfg = yaml.safe_load(open(ROOT / hcfg.cond_config))
    dist_cfg = yaml.safe_load(open(ROOT / hcfg.dist_config))
    models = load_hybrid_models(cond_cfg, dist_cfg, device, ROOT)

    y_cond, y_dist, u_gate, p0 = sample_hybrid_positive_cache(
        models["cond_gate"],
        models["cond_velocity"],
        models["cond_moment"],
        models["dist_velocity"],
        x_t,
        k=hcfg.k,
        cond_steps=hcfg.cond_steps,
        dist_steps=hcfg.dist_steps,
        scale=models["scale"],
        cond_cal=models["cond_cal"],
        dist_log_transform=models["dist_log_transform"],
        dist_log_positive=models["dist_log_positive"],
        dist_tail_scale=models["dist_tail_scale"],
        r_tail_scale=hcfg.r_tail_scale,
        seed=hcfg.seed,
    )

    blend_mode = str(cfg.get("blend_mode", "draw_split"))
    grid_rows = []
    for w in hcfg.w_dist_grid:
        samples = blend_cached_samples(
            y_cond, y_dist, u_gate, p0, float(w), mode=blend_mode
        )
        m = eval_branch_metrics(y_val, samples, p0)
        m["w_dist"] = float(w)
        m["blend_mode"] = blend_mode
        grid_rows.append(m)
        print(
            f"w_dist={w:.3f}: RMSE={m['mean_rmse']:.0f} zero={m['zero_mass_error_pooled']:.4f} "
            f"posW={m['positive_wasserstein']:.1f} tail={m['positive_tail_quantile_error']:.1f}"
        )

    cond_baseline = eval_branch_metrics(
        y_val, blend_cached_samples(y_cond, y_dist, u_gate, p0, 0.0, mode=blend_mode), p0
    )
    dist_baseline = eval_branch_metrics(
        y_val, blend_cached_samples(y_cond, y_dist, u_gate, p0, 1.0, mode=blend_mode), p0
    )

    w_best, best_m, rule = pick_w_dist(
        grid_rows,
        cond_baseline,
        dist_baseline,
        rmse_slack=hcfg.rmse_slack,
        max_zero_pooled=hcfg.max_zero_pooled,
        max_w_dist=hcfg.max_w_dist,
    )

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "hybrid_config": hcfg.to_dict(),
        "selection_rule": rule,
        "w_dist": w_best,
        "val_baseline_cond_w0": cond_baseline,
        "val_baseline_dist_w1": dist_baseline,
        "val_grid": grid_rows,
        "val_best": best_m,
    }
    (out_dir / "hybrid_calibration.json").write_text(
        json.dumps(payload, indent=2, default=float)
    )
    print(
        f"\nSelected w_dist={w_best:.3f} ({rule}): RMSE={best_m['mean_rmse']:.0f} "
        f"posW={best_m['positive_wasserstein']:.1f} tail={best_m['positive_tail_quantile_error']:.1f}"
    )
    print(f"Wrote {out_dir / 'hybrid_calibration.json'}")


if __name__ == "__main__":
    main()

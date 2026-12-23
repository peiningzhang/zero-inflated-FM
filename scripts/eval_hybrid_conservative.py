#!/usr/bin/env python3
"""Test eval for validation-tuned conservative hybrid."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
    sample_hybrid_conservative_multi,
    sample_hybrid_positive_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/branches/hybrid_conservative_meps.yaml"))
    parser.add_argument("--calibration", type=Path, default=Path("runs/branches/hybrid_conservative/hybrid_calibration.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/branches/hybrid_conservative"))
    parser.add_argument("--k-values", type=int, nargs="+", default=None)
    parser.add_argument("--w-dist", type=float, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    hcfg = HybridConservativeConfig(**{k: v for k, v in cfg.items() if k in HybridConservativeConfig.__dataclass_fields__})

    cal_path = ROOT / args.calibration
    w_dist = args.w_dist
    cond_steps = hcfg.cond_steps
    dist_steps = hcfg.dist_steps
    blend_mode = str(cfg.get("blend_mode", "draw_split"))
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        w_dist = float(cal["w_dist"]) if w_dist is None else w_dist
        hcfg_d = cal.get("hybrid_config", {})
        cond_steps = int(hcfg_d.get("cond_steps", cond_steps))
        dist_steps = int(hcfg_d.get("dist_steps", dist_steps))
        blend_mode = str(hcfg_d.get("blend_mode", blend_mode))
    elif w_dist is None:
        raise ValueError("Need --w-dist or existing hybrid_calibration.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    y_test, x_test = loaded["splits"]["test"][1], loaded["splits"]["test"][0]
    x_t = torch.from_numpy(x_test).to(device)

    cond_cfg = yaml.safe_load(open(ROOT / hcfg.cond_config))
    dist_cfg = yaml.safe_load(open(ROOT / hcfg.dist_config))
    models = load_hybrid_models(cond_cfg, dist_cfg, device, ROOT)

    k_list = args.k_values or [hcfg.k]
    grid = {}
    for k in k_list:
        t0 = time.perf_counter()
        if blend_mode == "convex":
            samples, p0 = sample_hybrid_conservative_multi(
                models["cond_gate"],
                models["cond_velocity"],
                models["cond_moment"],
                models["dist_gate"],
                models["dist_velocity"],
                x_t,
                k=k,
                cond_steps=cond_steps,
                dist_steps=dist_steps,
                scale=models["scale"],
                cond_cal=models["cond_cal"],
                dist_log_transform=models["dist_log_transform"],
                dist_log_positive=models["dist_log_positive"],
                dist_tail_scale=models["dist_tail_scale"],
                w_dist=w_dist,
                r_tail_scale=hcfg.r_tail_scale,
                seed=hcfg.seed,
            )
        else:
            y_cond, y_dist, u_gate, p0 = sample_hybrid_positive_cache(
                models["cond_gate"],
                models["cond_velocity"],
                models["cond_moment"],
                models["dist_velocity"],
                x_t,
                k=k,
                cond_steps=cond_steps,
                dist_steps=dist_steps,
                scale=models["scale"],
                cond_cal=models["cond_cal"],
                dist_log_transform=models["dist_log_transform"],
                dist_log_positive=models["dist_log_positive"],
                dist_tail_scale=models["dist_tail_scale"],
                r_tail_scale=hcfg.r_tail_scale,
                seed=hcfg.seed,
            )
            samples = blend_cached_samples(
                y_cond, y_dist, u_gate, p0, w_dist, mode=blend_mode
            )
        m = eval_branch_metrics(y_test, samples, p0)
        m["sec"] = time.perf_counter() - t0
        m["w_dist"] = w_dist
        m["blend_mode"] = blend_mode
        m["cond_steps"] = cond_steps
        m["dist_steps"] = dist_steps
        key = f"K{k}_cond{cond_steps}_dist{dist_steps}"
        grid[key] = m
        print(
            f"{key} w={w_dist:.3f}: RMSE={m['mean_rmse']:.0f} MAE={m['mean_mae']:.0f} "
            f"zero={m['zero_mass_error_pooled']:.4f} posW={m['positive_wasserstein']:.1f} "
            f"tail={m['positive_tail_quantile_error']:.1f} "
            f"q90={m.get('pos_q90_err', float('nan')):.1f} q95={m.get('pos_q95_err', float('nan')):.1f} "
            f"q99={m.get('pos_q99_err', float('nan')):.1f}"
        )

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "branch_eval_test.json"
    out_path.write_text(
        json.dumps(
            {
                "branch": "hybrid_conservative",
                "w_dist": w_dist,
                "blend_mode": blend_mode,
                "cond_steps": cond_steps,
                "dist_steps": dist_steps,
                "grid": grid,
            },
            indent=2,
            default=float,
        )
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

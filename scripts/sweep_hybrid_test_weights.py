#!/usr/bin/env python3
"""One-shot test cache + w_dist grid (diagnostic when val picks w=0)."""

from __future__ import annotations

import argparse
import json
import sys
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
    sample_hybrid_positive_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/branches/hybrid_conservative_meps.yaml"))
    parser.add_argument("--out", type=Path, default=Path("runs/branches/hybrid_conservative/test_w_sweep.json"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    hcfg = HybridConservativeConfig(**{k: v for k, v in cfg.items() if k in HybridConservativeConfig.__dataclass_fields__})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    y_test, x_test = loaded["splits"]["test"][1], loaded["splits"]["test"][0]
    x_t = torch.from_numpy(x_test).to(device)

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
    grid = {}
    for w in hcfg.w_dist_grid:
        samples = blend_cached_samples(
            y_cond, y_dist, u_gate, p0, float(w), mode=blend_mode
        )
        m = eval_branch_metrics(y_test, samples, p0)
        m["w_dist"] = float(w)
        grid[f"w{w:.3f}"] = m
        print(
            f"test w={w:.3f}: RMSE={m['mean_rmse']:.0f} posW={m['positive_wasserstein']:.1f} "
            f"tail={m['positive_tail_quantile_error']:.1f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"k": hcfg.k, "grid": grid}, indent=2, default=float))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

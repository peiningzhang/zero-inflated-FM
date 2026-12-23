#!/usr/bin/env python3
"""Multi-seed test eval + unit bootstrap CI for final MEPS candidates."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.metrics.bootstrap import bootstrap_metric_ci, summarize_multi_seed
from src.metrics.branch_metrics import eval_branch_metrics
from src.zifm.cond_residual import load_cond_residual_ckpt, sample_cond_residual_multi
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.hybrid_conservative import (
    blend_cached_samples,
    load_hybrid_models,
    sample_hybrid_positive_cache,
)
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


METRIC_KEYS = (
    "mean_rmse",
    "mean_mae",
    "zero_mass_error_pooled",
    "positive_wasserstein",
    "positive_tail_quantile_error",
    "pos_q90_err",
    "pos_q95_err",
    "pos_q99_err",
)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_cond(y_test, x_test, device, seed, k=200, steps=50):
    cfg = yaml.safe_load(open(ROOT / "configs/branches/cond_residual_meps.yaml"))
    run_dir = ROOT / cfg["run_dir"]
    hidden = int(cfg.get("hidden", 256))
    gate, velocity, moment, meta = load_cond_residual_ckpt(run_dir / "checkpoint.pt", device, hidden)
    scale = float(meta.get("tail_scale", cfg.get("tail_scale", 2.0)))
    r_tail = float(meta.get("inference_r_tail_scale", 1.0))
    cal = GateCalibration.load(run_dir / "gate_calibration.json")
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
    samples, p0 = sample_cond_residual_multi(
        gate, velocity, moment, x_t, k, steps, scale, cal, r_tail_scale=r_tail
    )
    return samples, p0, {"k": k, "steps": steps, "r_tail_scale": r_tail}


def sample_dist(y_test, x_test, device, seed, k=200, steps=20):
    cfg = yaml.safe_load(open(ROOT / "configs/branches/dist_ft_meps.yaml"))
    run_dir = ROOT / cfg["run_dir"]
    init_cfg = cfg
    if (run_dir / "config.yaml").exists():
        init_cfg = {**cfg, **yaml.safe_load(open(run_dir / "config.yaml"))}
    gate, velocity, meta = load_zifm_from_checkpoint(run_dir / "checkpoint.pt", init_cfg, device)
    log_t = load_log_transform(init_cfg, run_dir=run_dir, checkpoint_meta=meta)
    cal_path = run_dir / "gate_calibration.json"
    if not cal_path.exists():
        cal_path = ROOT / cfg["init_run_dir"] / "gate_calibration.json"
    cal = GateCalibration.load(cal_path)
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
    samples, p0 = sample_zifm_multi(
        gate, velocity, x_t, k=k, steps=steps, log_transform=log_t, calibration=cal
    )
    return samples, p0, {"k": k, "steps": steps}


def sample_logstd(y_test, x_test, device, seed, k=200, steps=50):
    cfg = yaml.safe_load(open(ROOT / "configs/meps_zifm_logstd.yaml"))
    run_dir = ROOT / "runs/meps_zifm_logstd"
    gate, velocity, meta = load_zifm_from_checkpoint(run_dir / "checkpoint.pt", cfg, device)
    log_t = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=meta)
    cal = GateCalibration.load(run_dir / "gate_calibration.json")
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
    samples, p0 = sample_zifm_multi(
        gate, velocity, x_t, k=k, steps=steps, log_transform=log_t, calibration=cal
    )
    return samples, p0, {"k": k, "steps": steps}


def sample_resume(y_test, x_test, device, seed, k=200, steps=50):
    cfg = yaml.safe_load(open(ROOT / "configs/meps_zifm_resume.yaml"))
    run_dir = ROOT / "runs/meps_zifm_resume"
    gate, velocity, meta = load_zifm_from_checkpoint(run_dir / "checkpoint.pt", cfg, device)
    log_t = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=meta)
    cal = GateCalibration.load(run_dir / "gate_calibration.json")
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
    samples, p0 = sample_zifm_multi(
        gate,
        velocity,
        x_t,
        k=k,
        steps=steps,
        log_transform=log_t,
        log_positive=bool(cfg.get("log_positive", False)),
        tail_scale=float(cfg.get("tail_scale", 2.0)),
        calibration=cal,
    )
    return samples, p0, {"k": k, "steps": steps}


def sample_hybrid(y_test, x_test, device, seed, w_dist, k=200, cond_steps=50, dist_steps=20):
    cfg = yaml.safe_load(open(ROOT / "configs/branches/hybrid_conservative_meps.yaml"))
    cond_cfg = yaml.safe_load(open(ROOT / cfg["cond_config"]))
    dist_cfg = yaml.safe_load(open(ROOT / cfg["dist_config"]))
    models = load_hybrid_models(cond_cfg, dist_cfg, device, ROOT)
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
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
        r_tail_scale=float(cfg.get("r_tail_scale", 1.0)),
        seed=seed,
    )
    samples = blend_cached_samples(
        y_cond, y_dist, u_gate, p0, w_dist, mode=str(cfg.get("blend_mode", "draw_split"))
    )
    return samples, p0, {
        "k": k,
        "cond_steps": cond_steps,
        "dist_steps": dist_steps,
        "w_dist": w_dist,
        "blend_mode": cfg.get("blend_mode", "draw_split"),
    }


def eval_one_candidate(
    name: str,
    sampler,
    y_test: np.ndarray,
    x_test: np.ndarray,
    device: torch.device,
    seeds: list[int],
    n_boot: int,
    boot_seed: int,
) -> dict:
    per_seed_point = []
    per_seed_boot = []
    meta = {}
    for seed in seeds:
        t0 = time.perf_counter()
        samples, p0, meta = sampler(y_test, x_test, device, seed)
        point = eval_branch_metrics(y_test, samples, p0)
        point["seed"] = seed
        point["sec"] = time.perf_counter() - t0
        per_seed_point.append(point)
        boot = bootstrap_metric_ci(
            y_test, samples, p0, n_boot=n_boot, seed=boot_seed + seed, metric_keys=METRIC_KEYS
        )
        for k in METRIC_KEYS:
            if k in point and k in boot:
                boot[k]["point"] = float(point[k])
        per_seed_boot.append(boot)
        print(
            f"[{name}] seed={seed} RMSE={point['mean_rmse']:.0f} "
            f"boot CI [{boot['mean_rmse']['ci_low']:.0f},{boot['mean_rmse']['ci_high']:.0f}] "
            f"tail={point['positive_tail_quantile_error']:.1f}"
        )

    seed_summary = summarize_multi_seed(per_seed_point, METRIC_KEYS)
    return {
        "name": name,
        "meta": meta,
        "per_seed": per_seed_point,
        "bootstrap_per_seed": per_seed_boot,
        "across_seed": seed_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 142, 242, 342, 442])
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--boot-seed", type=int, default=0)
    parser.add_argument("--hybrid-cal", type=Path, default=Path("runs/branches/hybrid_conservative/hybrid_calibration.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/branches/final_candidates_uncertainty.json"))
    args = parser.parse_args()

    cal_path = ROOT / args.hybrid_cal
    w_dist = 0.4
    selection_rule = "pending"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        w_dist = float(cal["w_dist"])
        selection_rule = cal.get("selection_rule", "")
    print(f"Hybrid w_dist from val calibration: {w_dist:.3f} ({selection_rule})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(ROOT / "configs/branches/hybrid_conservative_meps.yaml"))
    loaded = load_dataset(cfg)
    y_test, x_test = loaded["splits"]["test"][1], loaded["splits"]["test"][0]

    results = {
        "seeds": args.seeds,
        "n_bootstrap": args.n_bootstrap,
        "hybrid_w_dist_val": w_dist,
        "hybrid_selection_rule": selection_rule,
        "candidates": [],
    }

    specs = [
        ("ZIFM resume (cal)", lambda y, x, d, s: sample_resume(y, x, d, s)),
        ("logstd (cal)", lambda y, x, d, s: sample_logstd(y, x, d, s)),
        ("cond_residual", lambda y, x, d, s: sample_cond(y, x, d, s)),
        ("dist_ft", lambda y, x, d, s: sample_dist(y, x, d, s)),
        (
            f"hybrid draw_split w={w_dist:.2f}",
            lambda y, x, d, s, w=w_dist: sample_hybrid(y, x, d, s, w),
        ),
    ]

    for name, sampler in specs:
        results["candidates"].append(
            eval_one_candidate(
                name, sampler, y_test, x_test, device, args.seeds, args.n_bootstrap, args.boot_seed
            )
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=float))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

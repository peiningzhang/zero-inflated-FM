#!/usr/bin/env python3
"""Old vs new sampler equivalence audit (same split, seed, K, steps, ckpt, cal)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.eval.meps_candidate_samplers import CandidateRunner, set_seed, spec_from_dict
from src.metrics.branch_metrics import eval_branch_metrics
from src.metrics.meps_unified import eval_sampling_metrics
from src.zifm.cond_residual import load_cond_residual_ckpt, sample_cond_residual_multi
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


def old_sample_cond_residual(x_test, device, seed, k=200, steps=50):
    cfg = yaml.safe_load(open(ROOT / "configs/branches/cond_residual_meps.yaml"))
    run_dir = ROOT / cfg["run_dir"]
    hidden = int(cfg.get("hidden", 256))
    gate, velocity, moment, meta = load_cond_residual_ckpt(run_dir / "checkpoint.pt", device, hidden)
    scale = float(meta.get("tail_scale", cfg.get("tail_scale", 2.0)))
    r_tail = float(meta.get("inference_r_tail_scale", 1.0))
    cal = GateCalibration.load(run_dir / "gate_calibration.json")
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
    return sample_cond_residual_multi(
        gate, velocity, moment, x_t, k, steps, scale, cal, r_tail_scale=r_tail
    )


def old_sample_resume(x_test, device, seed, k=200, steps=50):
    cfg = yaml.safe_load(open(ROOT / "configs/meps_zifm_resume.yaml"))
    run_dir = ROOT / "runs/meps_zifm_resume"
    gate, velocity, meta = load_zifm_from_checkpoint(run_dir / "checkpoint.pt", cfg, device)
    log_t = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=meta)
    cal = GateCalibration.load(run_dir / "gate_calibration.json")
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
    return sample_zifm_multi(
        gate, velocity, x_t, k=k, steps=steps,
        log_transform=log_t,
        log_positive=bool(cfg.get("log_positive", False)),
        tail_scale=float(cfg.get("tail_scale", 2.0)),
        calibration=cal,
    )


def old_sample_logstd(x_test, device, seed, k=200, steps=50):
    cfg = yaml.safe_load(open(ROOT / "configs/meps_zifm_logstd.yaml"))
    run_dir = ROOT / "runs/meps_zifm_logstd"
    gate, velocity, meta = load_zifm_from_checkpoint(run_dir / "checkpoint.pt", cfg, device)
    log_t = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=meta)
    cal = GateCalibration.load(run_dir / "gate_calibration.json")
    set_seed(seed)
    x_t = torch.from_numpy(x_test).to(device)
    return sample_zifm_multi(
        gate, velocity, x_t, k=k, steps=steps, log_transform=log_t, calibration=cal
    )


def compare(name: str, old_samp, old_p0, new_samp, new_p0, y_test):
    rmse_old = float(np.sqrt(mean_squared_error(y_test, old_samp.mean(axis=1))))
    rmse_new = float(np.sqrt(mean_squared_error(y_test, new_samp.mean(axis=1))))
    max_abs = float(np.max(np.abs(old_samp - new_samp)))
    mean_abs = float(np.mean(np.abs(old_samp - new_samp)))
    p0_max = float(np.max(np.abs(old_p0 - new_p0)))
    return {
        "candidate": name,
        "rmse_old": rmse_old,
        "rmse_new": rmse_new,
        "rmse_delta": rmse_new - rmse_old,
        "samples_max_abs_diff": max_abs,
        "samples_mean_abs_diff": mean_abs,
        "p0_max_abs_diff": p0_max,
        "samples_allclose": bool(np.allclose(old_samp, new_samp, rtol=0, atol=1e-5)),
        "p0_allclose": bool(np.allclose(old_p0, new_p0, rtol=0, atol=1e-7)),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"])
    args = parser.parse_args()

    with open(ROOT / "configs/meps_final_candidates.yaml") as f:
        cfg = yaml.safe_load(f)
    loaded = load_dataset(cfg)
    y, x = loaded["splits"][args.split][1], loaded["splits"][args.split][0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner = CandidateRunner(ROOT, device)

    specs = {c["id"]: spec_from_dict(ROOT, c) for c in cfg["candidates"]}
    old_fns = {
        "resume": old_sample_resume,
        "logstd": old_sample_logstd,
        "cond_residual": old_sample_cond_residual,
    }

    rows = []
    for cid, old_fn in old_fns.items():
        spec = specs[cid]
        steps = spec.sample_steps
        old_s, old_p0 = old_fn(x, device, args.seed, k=args.k, steps=steps)
        new_s, new_p0, _, _ = runner.sample(spec, x, args.seed, k=args.k)
        rows.append(compare(cid, old_s, old_p0, new_s, new_p0, y))

    # dist_ft old via eval_zifm_branches pattern
    dist_cfg = yaml.safe_load(open(ROOT / "configs/branches/dist_ft_meps.yaml"))
    dist_run = ROOT / dist_cfg["run_dir"]
    init_cfg = dist_cfg
    if (dist_run / "config.yaml").exists():
        init_cfg = {**dist_cfg, **yaml.safe_load(open(dist_run / "config.yaml"))}
    gate, velocity, meta = load_zifm_from_checkpoint(dist_run / "checkpoint.pt", init_cfg, device)
    log_t = load_log_transform(init_cfg, run_dir=dist_run, checkpoint_meta=meta)
    cal_path = dist_run / "gate_calibration.json"
    if not cal_path.exists():
        cal_path = ROOT / dist_cfg["init_run_dir"] / "gate_calibration.json"
    cal = GateCalibration.load(cal_path)
    set_seed(args.seed)
    x_t = torch.from_numpy(x).to(device)
    old_dist, old_p0_dist = sample_zifm_multi(
        gate, velocity, x_t, k=args.k, steps=20, log_transform=log_t, calibration=cal
    )
    new_dist, new_p0_dist, _, _ = runner.sample(specs["dist_ft"], x, args.seed, k=args.k)
    rows.append(compare("dist_ft", old_dist, old_p0_dist, new_dist, new_p0_dist, y))

    # Reference JSON RMSE from prior evals
    refs = {}
    br = ROOT / "runs/branches/cond_residual_meps/branch_eval_test.json"
    if br.exists():
        refs["cond_residual_branch_eval_K200_steps50"] = json.loads(br.read_text())["grid"]["K200_steps50"]["mean_rmse"]
    unc = ROOT / "runs/branches/final_candidates_uncertainty.json"
    if unc.exists():
        for cand in json.loads(unc.read_text()).get("candidates", []):
            if cand["name"] == "cond_residual":
                for ps in cand["per_seed"]:
                    if ps.get("seed") == args.seed:
                        refs["cond_residual_uncertainty_seed42"] = ps["mean_rmse"]
    fin = ROOT / "runs/meps_final_eval/final_candidates_eval.json"
    if fin.exists():
        for cand in json.loads(fin.read_text()).get("candidates", []):
            for ps in cand.get("per_seed_test", []):
                if ps.get("seed") == args.seed and cand["id"] == "cond_residual":
                    refs["cond_residual_unified_seed42"] = ps["mean_rmse"]

    zr = float((y == 0).mean())
    expected_zr_42 = 0.15780089153046062
    split_note = None
    if abs(zr - expected_zr_42) > 1e-4:
        split_note = (
            f"test zero_rate={zr:.6f} differs from canonical seed=42 ({expected_zr_42:.6f}). "
            "Likely configs/meps_final_candidates.yaml missing seed: 42."
        )

    out = {
        "audit": {
            "split": args.split,
            "seed": args.seed,
            "k": args.k,
            "n": int(len(y)),
            "y_mean": float(y.mean()),
            "y_max": float(y.max()),
            "zero_rate": zr,
            "expected_zero_rate_seed42": expected_zr_42,
            "split_warning": split_note,
        },
        "comparisons": rows,
        "reference_rmse": refs,
    }
    out_path = ROOT / "runs/meps_final_eval/sampler_equivalence_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

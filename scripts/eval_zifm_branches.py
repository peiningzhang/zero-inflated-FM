#!/usr/bin/env python3
"""Evaluate ZIFM high-risk branches on MEPS test."""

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
from src.metrics.branch_metrics import eval_branch_metrics
from src.zifm.body_tail import BodyTailCalibration, TailExceedanceHead, sample_body_tail_joint
from src.zifm.cond_residual import load_cond_residual_ckpt, sample_cond_residual
from src.zifm.frozen_sampler import FrozenZIFMSampler
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


def sample_cond_residual_multi(gate, velocity, moment, x, k, steps, scale, cal, device):
    gate.eval()
    velocity.eval()
    moment.eval()
    n = x.shape[0]
    p0 = gate_prob_zero_local(gate, x, cal)
    chunks = []
    for start in range(0, n, 512):
        end = min(start + 512, n)
        xb = x[start:end]
        p0_b = torch.from_numpy(p0[start:end]).to(device, dtype=xb.dtype)
        x_rep = xb.repeat_interleave(k, dim=0)
        p0_rep = p0_b.repeat_interleave(k)
        y, _, _ = sample_cond_residual(
            gate, velocity, moment, x_rep, steps, scale, cal, p0_override=p0_rep
        )
        nb = xb.shape[0]
        chunks.append(y.view(nb, k).cpu().numpy())
    return np.concatenate(chunks, 0), p0


def gate_prob_zero_local(gate, x, cal):
    from src.zifm.flow import gate_prob_zero
    return gate_prob_zero(gate, x, cal).cpu().numpy()


def eval_cond_residual(cfg, run_dir, device, y_test, x_test, k_list, steps_list):
    ckpt = run_dir / "checkpoint.pt"
    hidden = int(cfg.get("hidden", 256))
    gate, velocity, moment, meta = load_cond_residual_ckpt(ckpt, device, hidden)
    scale = float(meta.get("tail_scale", cfg.get("tail_scale", 2.0)))
    cal = None
    if (run_dir / "gate_calibration.json").exists():
        cal = GateCalibration.load(run_dir / "gate_calibration.json")
    x_t = torch.from_numpy(x_test).to(device)
    out = {}
    for steps in steps_list:
        for k in k_list:
            t0 = time.perf_counter()
            samples, p0 = sample_cond_residual_multi(
                gate, velocity, moment, x_t, k, steps, scale, cal, device
            )
            m = eval_branch_metrics(y_test, samples, p0)
            m["sec"] = time.perf_counter() - t0
            m["sample_steps"] = steps
            out[f"K{k}_steps{steps}"] = m
            print_branch("cond_residual", k, steps, m)
    return out


def eval_body_tail(cfg, run_dir, device, y_test, x_test, k_list, steps_list):
    body_run = ROOT / cfg["body_run_dir"]
    body_cfg = yaml.safe_load(open(ROOT / cfg.get("body_config", "configs/meps_zifm_logstd.yaml")))
    frozen = FrozenZIFMSampler.from_run(
        ROOT, ROOT / cfg.get("body_config", "configs/meps_zifm_logstd.yaml"),
        body_run / "checkpoint.pt", device, body_run / "gate_calibration.json",
    )
    th = json.loads((run_dir / "threshold.json").read_text())["threshold"]
    head = TailExceedanceHead(x_test.shape[1], int(cfg.get("hidden", 128))).to(device)
    head.load_state_dict(torch.load(run_dir / "tail_head.pt", map_location=device, weights_only=False)["tail_head"])
    bt_cal = BodyTailCalibration.from_dict(json.loads((run_dir / "body_tail_calibration.json").read_text()))
    x_t = torch.from_numpy(x_test).to(device)
    out = {}
    for steps in steps_list:
        for k in k_list:
            t0 = time.perf_counter()
            samples, p0 = sample_body_tail_joint(frozen, head, bt_cal, x_t, k, steps)
            m = eval_branch_metrics(y_test, samples, p0)
            m["sec"] = time.perf_counter() - t0
            m["threshold"] = th
            out[f"K{k}_steps{steps}"] = m
            print_branch("body_tail", k, steps, m)
    return out


def eval_dist_ft(cfg, run_dir, device, y_test, x_test, k_list, steps_list):
    init_cfg = cfg
    init_path = run_dir / "config.yaml"
    if init_path.exists():
        init_cfg = {**cfg, **yaml.safe_load(open(init_path))}
    gate, velocity, meta = load_zifm_from_checkpoint(run_dir / "checkpoint.pt", init_cfg, device)
    log_t = load_log_transform(init_cfg, run_dir=run_dir, checkpoint_meta=meta)
    cal_path = run_dir / "gate_calibration.json"
    if not cal_path.exists():
        cal_path = ROOT / cfg["init_run_dir"] / "gate_calibration.json"
    cal = GateCalibration.load(cal_path)
    x_t = torch.from_numpy(x_test).to(device)
    out = {}
    for steps in steps_list:
        for k in k_list:
            t0 = time.perf_counter()
            samples, p0 = sample_zifm_multi(
                gate, velocity, x_t, k=k, steps=steps,
                log_transform=log_t, calibration=cal,
            )
            m = eval_branch_metrics(y_test, samples, p0)
            m["sec"] = time.perf_counter() - t0
            out[f"K{k}_steps{steps}"] = m
            print_branch("dist_ft", k, steps, m)
    return out


def print_branch(name, k, steps, m):
    print(
        f"[{name}] K={k} steps={steps} RMSE={m['mean_rmse']:.0f} MAE={m['mean_mae']:.0f} "
        f"zero={m['zero_mass_error_pooled']:.4f} posW={m['positive_wasserstein']:.1f} "
        f"tail={m['positive_tail_quantile_error']:.1f} "
        f"q90={m.get('pos_q90_err', float('nan')):.1f} q95={m.get('pos_q95_err', float('nan')):.1f} "
        f"q99={m.get('pos_q99_err', float('nan')):.1f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--branch", type=str, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--k-values", type=int, nargs="+", default=[100, 200, 500])
    parser.add_argument("--sample-steps", type=int, nargs="+", default=[20, 50])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_dir = ROOT / args.run_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    y_test, x_test = loaded["splits"]["test"][1], loaded["splits"]["test"][0]

    if args.branch == "cond_residual":
        grid = eval_cond_residual(cfg, run_dir, device, y_test, x_test, args.k_values, args.sample_steps)
    elif args.branch == "body_tail":
        grid = eval_body_tail(cfg, run_dir, device, y_test, x_test, args.k_values, args.sample_steps)
    elif args.branch == "dist_ft":
        grid = eval_dist_ft(cfg, run_dir, device, y_test, x_test, args.k_values, args.sample_steps)
    else:
        raise ValueError(args.branch)

    out_path = run_dir / "branch_eval_test.json"
    out_path.write_text(json.dumps({"branch": args.branch, "grid": grid}, indent=2, default=float))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

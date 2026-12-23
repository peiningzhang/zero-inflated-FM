#!/usr/bin/env python3
"""Evaluate residual ZI-TabCascade variants (blend-only and trained residual)."""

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
from src.metrics.multi_sample import compute_multisample_metrics
from src.zifm.frozen_sampler import FrozenZIFMSampler
from src.zi_tabcascade.highres_cfm import apply_residual_blend
from src.zi_tabcascade.model import ConditionalCascade, _xy
from src.zi_tabcascade.residual_model import ResidualCascade


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_alpha_grid(s: str) -> list[list[float]]:
    # format: "0,0.1,0.1,0.1,0.2;0,0.15,0.15,0.1,0.25"
    grids: list[list[float]] = []
    for part in s.split(";"):
        vals = [float(x.strip()) for x in part.split(",") if x.strip()]
        if vals:
            grids.append(vals)
    return grids


def sample_bucket_ids(model: ConditionalCascade, x: np.ndarray, k: int, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        xt = torch.as_tensor(x, dtype=torch.float32, device=device)
        h = model.encode(xt)
        b = model.lowres.sample_b(h.repeat_interleave(k, dim=0)).view(len(x), k)
    return b.cpu().numpy()


def eval_variant_b(
    cfg: dict,
    device: torch.device,
    k_values: list[int],
    alpha_grid: list[list[float]],
) -> dict:
    loaded = load_dataset(cfg)
    x_test, y_test = _xy(loaded["splits"]["test"])
    y_test = y_test.reshape(-1)

    dual_cfg = load_config(ROOT / cfg["dual_tail_config"])
    dual_model = ConditionalCascade.load(ROOT / dual_cfg["run_dir"], device=device, cfg=dual_cfg)
    frozen = FrozenZIFMSampler.from_run(
        ROOT,
        ROOT / cfg["zifm_config"],
        ROOT / cfg["zifm_checkpoint"],
        device,
        ROOT / cfg.get("zifm_calibration", "runs/meps_zifm_resume/gate_calibration.json"),
    )

    out = {"variant": "blend_only", "by_alpha": {}}
    for alpha in alpha_grid:
        tag = ",".join(f"{a:.2f}" for a in alpha)
        out["by_alpha"][tag] = {"alpha": alpha, "by_k": {}}
        for k in k_values:
            t0 = time.perf_counter()
            y_cfm = dual_model.sample(x_test, k=k, steps=int(cfg.get("sample_steps", 50)))
            b = sample_bucket_ids(dual_model, x_test, k, device)
            x_t = torch.as_tensor(x_test, dtype=torch.float32, device=device)
            y_zifm, p0 = frozen.sample_numpy(x_t, n_draws=k, steps=int(cfg.get("sample_steps", 50)))
            y_blend = apply_residual_blend(y_cfm, y_zifm, b, alpha)
            m = compute_multisample_metrics(y_test, y_blend, gate_p0=p0, x=x_test)
            m["total_sampling_sec"] = time.perf_counter() - t0
            out["by_alpha"][tag]["by_k"][str(k)] = m
    return out


def eval_variant_a(cfg: dict, device: torch.device, k_values: list[int]) -> dict:
    loaded = load_dataset(cfg)
    x_test, y_test = _xy(loaded["splits"]["test"])
    y_test = y_test.reshape(-1)
    frozen = FrozenZIFMSampler.from_run(
        ROOT,
        ROOT / cfg["zifm_config"],
        ROOT / cfg["zifm_checkpoint"],
        device,
        ROOT / cfg.get("zifm_calibration", "runs/meps_zifm_resume/gate_calibration.json"),
    )
    model = ResidualCascade.load(ROOT / cfg["run_dir"], frozen, cfg, device=device)
    out = {"variant": "trained_residual", "by_k": {}}
    for k in k_values:
        t0 = time.perf_counter()
        samples = model.sample(x_test, k=k, steps=int(cfg.get("sample_steps", 50)))
        m = compute_multisample_metrics(y_test, samples, x=x_test)
        m["total_sampling_sec"] = time.perf_counter() - t0
        out["by_k"][str(k)] = m
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--mode", choices=["blend", "residual"], default="blend")
    p.add_argument("--k-values", type=int, nargs="+", default=None)
    p.add_argument(
        "--alpha-grid",
        type=str,
        default="0,0.10,0.10,0.10,0.20;0,0.15,0.15,0.10,0.25",
    )
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    dev_name = cfg.get("device", "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)
    k_values = args.k_values or cfg.get("k_values") or [int(cfg.get("eval_k", 100))]

    if args.mode == "blend":
        results = eval_variant_b(cfg, device, k_values, parse_alpha_grid(args.alpha_grid))
    else:
        results = eval_variant_a(cfg, device, k_values)

    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out or (run_dir / f"residual_eval_{args.mode}.json")
    out_path.write_text(json.dumps(results, indent=2))

    if args.mode == "residual":
        for k in k_values:
            key = str(int(k))
            if key in results["by_k"]:
                (run_dir / f"metrics_k{key}.json").write_text(
                    json.dumps(results["by_k"][key], indent=2)
                )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

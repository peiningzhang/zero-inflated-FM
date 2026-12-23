"""Dataset-agnostic unified benchmark evaluation helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.baselines.meps_models import fit_predict_baselines_unified, get_baseline_registry
from src.data.loaders import load_dataset
from src.metrics.meps_unified import eval_sampling_metrics, fit_f1_threshold, summarize_across_seeds
from src.models.mlp import VelocityMLP, ZeroGateMLP
from src.zifm.flow import sample_cfm_multi, sample_zifm_multi
from src.zifm.positive_transform import load_log_transform

METRIC_KEYS = (
    "mean_rmse",
    "mean_mae",
    "gate_roc_auc",
    "gate_pr_auc",
    "gate_brier",
    "gate_f1",
    "zero_mass_error_pooled",
    "subgroup_zero_mass_error",
    "zero_log_loss",
    "positive_ks",
    "positive_wasserstein",
    "positive_tail_quantile_error",
    "pos_q90_err",
    "pos_q95_err",
    "pos_q99_err",
    "sample_crps",
    "pinball_q50",
    "pinball_q90",
    "pinball_q95",
    "pinball_q99",
    "coverage_80",
    "coverage_90",
    "tail_weighted_crps",
    "top_decile_crps",
)


def _load_zifm_sampler(
    root: Path,
    run_dir: Path,
    cfg_path: Path,
    device: torch.device,
):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=True)
    x_dim = int(cfg.get("x_dim") or ckpt.get("x_dim", 5))
    hidden = int(cfg.get("hidden", 128))
    method = cfg["method"]
    log_positive = bool(cfg.get("log_positive", False))
    tail_scale = float(cfg.get("tail_scale", 1.0))
    steps = int(cfg.get("sample_steps", 50))
    log_transform = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=ckpt)

    if method == "zifm":
        gate = ZeroGateMLP(x_dim, hidden).to(device)
        velocity = VelocityMLP(x_dim, hidden).to(device)
        gate.load_state_dict(ckpt["gate"])
        velocity.load_state_dict(ckpt["velocity"])
        gate.eval()
        velocity.eval()

        def sample_fn(x_np, k, seed):
            torch.manual_seed(seed)
            x_t = torch.from_numpy(x_np).to(device)
            samples, p0 = sample_zifm_multi(
                gate, velocity, x_t, k=k, steps=steps,
                log_positive=log_positive, tail_scale=tail_scale,
                log_transform=log_transform,
            )
            return samples, p0

        return sample_fn, method

    velocity = VelocityMLP(x_dim, hidden).to(device)
    velocity.load_state_dict(ckpt["velocity"])
    velocity.eval()

    def sample_fn(x_np, k, seed):
        torch.manual_seed(seed)
        x_t = torch.from_numpy(x_np).to(device)
        samples = sample_cfm_multi(
            velocity, x_t, k=k, steps=steps,
            log_positive=log_positive, tail_scale=tail_scale,
            log_transform=log_transform,
        )
        p0 = np.zeros(len(x_np), dtype=np.float32)
        return samples, p0

    return sample_fn, method


def eval_baselines_on_splits(
    splits: dict,
    baseline_names: list[str],
    k: int = 200,
    seed: int = 42,
) -> list[dict]:
    data = {
        "train": splits["train"],
        "val": splits["val"],
        "test": splits["test"],
    }
    raw = fit_predict_baselines_unified(data, models=baseline_names, k=k, seed=seed)
    y_val, y_test = raw["_splits"]["y_val"], raw["_splits"]["y_test"]
    x_val, x_test = raw["_splits"]["x_val"], raw["_splits"]["x_test"]
    out = []
    for name in baseline_names:
        if name not in raw:
            continue
        entry = raw[name]
        thr, f1_val = fit_f1_threshold(entry["p0_val"], y_val)
        m = eval_sampling_metrics(y_test, entry["samples_test"], entry["p0_test"], x_test, thr)
        m["train_time_sec"] = entry["train_time_sec"]
        out.append({
            "id": name,
            "name": name,
            "family": "baseline",
            "f1_threshold": thr,
            "val_gate_f1": f1_val,
            "metrics": {k2: float(v) for k2, v in m.items() if isinstance(v, (int, float, np.floating))},
        })
    return out


def eval_generative_run(
    root: Path,
    run_dir: Path,
    cfg_path: Path,
    splits: dict,
    seeds: list[int],
    k: int,
    device: torch.device,
) -> dict:
    sample_fn, method = _load_zifm_sampler(root, run_dir, cfg_path, device)
    y_val, x_val = splits["val"][1], splits["val"][0]
    y_test, x_test = splits["test"][1], splits["test"][0]

    _, p0_val = sample_fn(x_val, k=1, seed=seeds[0])
    thr, f1_val = fit_f1_threshold(p0_val, y_val)

    per_seed = []
    for seed in seeds:
        t0 = time.perf_counter()
        samples, p0 = sample_fn(x_test, k=k, seed=seed)
        elapsed = time.perf_counter() - t0
        m = eval_sampling_metrics(y_test, samples, p0, x_test, thr)
        m["seed"] = seed
        m["sampling_sec"] = elapsed
        per_seed.append(m)

    return {
        "id": run_dir.name,
        "name": run_dir.name,
        "family": "generative",
        "method": method,
        "f1_threshold": thr,
        "val_gate_f1": f1_val,
        "per_seed": per_seed,
        "across_seed": summarize_across_seeds(per_seed, METRIC_KEYS),
    }


def run_precip_benchmark(root: Path, cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    k = int(cfg.get("k", 200))
    seeds = cfg.get("seeds", [42, 142, 242])
    baseline_names = cfg.get("baselines", ["tweedie", "two_part_lognormal"])

    results: dict[str, Any] = {
        "protocol": {"dataset": "precip", "seed": cfg.get("seed", 42), "k": k, "seeds": seeds},
        "baselines": eval_baselines_on_splits(splits, baseline_names, k=k, seed=seeds[0]),
        "generative": [],
    }

    for key, cfg_name in [("zifm", "precip_zifm.yaml"), ("vanilla", "precip_vanilla_cfm.yaml")]:
        run_key = f"{key}_run_dir"
        if run_key not in cfg:
            continue
        run_dir = root / cfg[run_key]
        cfg_path = root / "configs" / cfg_name
        if not (run_dir / "checkpoint.pt").exists():
            continue
        results["generative"].append(
            eval_generative_run(root, run_dir, cfg_path, splits, seeds, k, device)
        )
    return results

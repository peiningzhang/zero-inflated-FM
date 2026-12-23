#!/usr/bin/env python3
"""Unified MEPS final candidate evaluation (gate p0 + multi-seed sampling)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.eval.meps_candidate_samplers import CandidateRunner, spec_from_dict
from src.metrics.bootstrap import bootstrap_metric_ci
from src.metrics.meps_unified import (
    eval_sampling_metrics,
    fit_f1_threshold,
    hybrid_nfe_per_draw,
    summarize_across_seeds,
    zifm_nfe_per_draw,
)

SUMMARY_KEYS = (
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
    "sampling_sec",
    "sec_per_draw",
    "nfe_per_draw",
)


def nfe_for_spec(spec, k: int) -> float:
    if spec.sampler == "hybrid":
        return hybrid_nfe_per_draw(k, spec.w_dist, spec.cond_steps, spec.dist_steps)
    return zifm_nfe_per_draw(spec.sample_steps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/meps_final_candidates.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/meps_final_eval"))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--bootstrap", type=int, default=0, help="If >0, run unit bootstrap (supplementary)")
    parser.add_argument("--skip-k-sweep", action="store_true")
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    seeds = args.seeds or cfg.get("seeds", [42, 142, 242, 342, 442])
    k_main = int(cfg.get("k_main", 200))
    k_sweep = cfg.get("k_sweep", [100, 200, 500])

    device = __import__("torch").device("cuda" if __import__("torch").cuda.is_available() else "cpu")
    data_seed = int(cfg.get("seed", 42))
    loaded = load_dataset({**cfg, "seed": data_seed})
    y_val, x_val = loaded["splits"]["val"][1], loaded["splits"]["val"][0]
    y_test, x_test = loaded["splits"]["test"][1], loaded["splits"]["test"][0]
    dataset = cfg.get("dataset", "meps")
    zr_test = float((y_test == 0).mean())
    expected_zr = cfg.get("expected_test_zero_rate")
    if expected_zr is not None:
        if abs(zr_test - float(expected_zr)) > 1e-4:
            raise RuntimeError(
                f"{dataset} test zero_rate={zr_test:.6f} != expected {expected_zr} (seed={data_seed})."
            )
    elif dataset == "meps":
        if abs(zr_test - 0.15780089153046062) > 1e-4:
            raise RuntimeError(
                f"MEPS test zero_rate={zr_test:.6f} != expected 0.157801 (seed={data_seed}). "
                "Set seed: 42 in configs/meps_final_candidates.yaml."
            )

    runner = CandidateRunner(ROOT, device)
    specs = [spec_from_dict(ROOT, c) for c in cfg["candidates"]]

    hybrid_cal = {}
    hcal_path = None
    if dataset == "meps":
        hcal_path = ROOT / cfg.get("hybrid", {}).get(
            "calibration_path", "runs/branches/hybrid_conservative/hybrid_calibration.json"
        )
        if hcal_path.exists():
            hybrid_cal = json.loads(hcal_path.read_text())

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    f1_thresholds: dict[str, dict] = {}
    candidates_out = []

    for spec in specs:
        print(f"\n=== {spec.id}: Phase A (val gate + F1 threshold) ===", flush=True)
        p0_val = runner.gate_p0(spec, x_val)
        thr, f1_val = fit_f1_threshold(p0_val, y_val)
        f1_thresholds[spec.id] = {
            "split": "val",
            "gate_f1_threshold": thr,
            "gate_f1_val": f1_val,
            "gate_shared_with": spec.gate_shared_with,
        }

        p0_test = runner.gate_p0(spec, x_test)
        gate_test = eval_sampling_metrics(
            y_test, np.zeros((len(y_test), 1)), p0_test, x_test, thr
        )
        # gate-only fields from p0 (samples placeholder unused for gate metrics)
        val_gate = eval_sampling_metrics(
            y_val, np.zeros((len(y_val), 1)), p0_val, x_val, thr
        )

        print(f"=== {spec.id}: Phase B (test K={k_main}, seeds={seeds}) ===", flush=True)
        per_seed = []
        boot_list = []
        for seed in seeds:
            t0 = time.perf_counter()
            samples, p0, elapsed, meta = runner.sample(spec, x_test, seed, k=k_main)
            m = eval_sampling_metrics(y_test, samples, p0, x_test, thr)
            m["seed"] = seed
            m["sampling_sec"] = meta.get("sampling_sec", elapsed)
            m["sec_per_draw"] = meta.get("sec_per_draw", elapsed / (len(y_test) * k_main))
            m["nfe_per_draw"] = nfe_for_spec(spec, k_main)
            per_seed.append(m)
            print(
                f"  seed={seed} RMSE={m['mean_rmse']:.0f} "
                f"gate_auc={m.get('gate_roc_auc', float('nan')):.4f} "
                f"tail={m.get('positive_tail_quantile_error', float('nan')):.1f} "
                f"sec={m['sampling_sec']:.1f}",
                flush=True,
            )
            if args.bootstrap > 0:
                boot = bootstrap_metric_ci(
                    y_test,
                    samples,
                    p0,
                    n_boot=args.bootstrap,
                    seed=seed,
                    metric_keys=(
                        "mean_rmse",
                        "positive_tail_quantile_error",
                        "positive_wasserstein",
                        "gate_brier",
                    ),
                )
                boot_list.append(boot)

        k_sweep_out: dict[str, dict] = {}
        if not args.skip_k_sweep:
            print(f"=== {spec.id}: Phase C (RMSE vs K) ===", flush=True)
            for k in k_sweep:
                sweep_seeds = []
                for seed in seeds:
                    samples, _, _, _ = runner.sample(spec, x_test, seed, k=k)
                    m = eval_sampling_metrics(y_test, samples, runner.gate_p0(spec, x_test), x_test, thr)
                    sweep_seeds.append({"seed": seed, "mean_rmse": m["mean_rmse"],
                                        "positive_tail_quantile_error": m.get("positive_tail_quantile_error")})
                rmses = [s["mean_rmse"] for s in sweep_seeds]
                k_sweep_out[str(k)] = {
                    "per_seed": sweep_seeds,
                    "mean_rmse_mean": float(np.mean(rmses)),
                    "mean_rmse_std": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
                }
                print(f"  K={k} RMSE={np.mean(rmses):.0f}±{np.std(rmses):.0f}", flush=True)

        entry = {
            "id": spec.id,
            "name": spec.name,
            "gate_shared_with": spec.gate_shared_with,
            "gate_note": (
                "Zero-gate metrics use p0(x) only; hybrid shares cond_residual gate — "
                "gate AUC/F1/Brier match cond_residual; positive-path metrics differ."
                if spec.id == "hybrid"
                else None
            ),
            "k_main": k_main,
            "f1_threshold": thr,
            "val_gate_metrics": {k: val_gate[k] for k in val_gate if not k.startswith("diagnostic")},
            "test_gate_metrics_point": {k: gate_test[k] for k in gate_test if not k.startswith("diagnostic")},
            "per_seed_test": per_seed,
            "across_seed_test": summarize_across_seeds(per_seed, SUMMARY_KEYS),
            "k_sweep_test": k_sweep_out,
            "sampler_meta": meta if per_seed else {},
        }
        if boot_list:
            supp_path = out_dir / "supplementary" / f"bootstrap_{spec.id}.json"
            supp_path.parent.mkdir(parents=True, exist_ok=True)
            supp_path.write_text(json.dumps(boot_list, indent=2, default=float))
            entry["bootstrap_supplementary"] = str(supp_path.relative_to(ROOT))

        candidates_out.append(entry)

    protocol = {
        "dataset": dataset,
        "data_split_seed": data_seed,
        "zero_label": "1[y == 0]",
        "zero_score": "gate p0(x) calibrated",
        "f1_threshold_split": "validation only",
        "hybrid_w_dist": float(cfg.get("hybrid", {}).get("w_dist", 0.4)),
        "hybrid_blend_mode": str(cfg.get("hybrid", {}).get("blend_mode", "draw_split")),
        "eval_seeds": seeds,
        "k_main": k_main,
        "test_zero_rate": zr_test,
    }
    if expected_zr is not None:
        protocol["expected_test_zero_rate"] = float(expected_zr)
    elif dataset == "meps":
        protocol["expected_test_zero_rate"] = 0.15780089153046062
    if dataset == "meps" and hcal_path is not None and hcal_path.exists():
        protocol["hybrid_selection"] = hybrid_cal.get("selection_rule")
        protocol["hybrid_calibration_path"] = str(hcal_path.relative_to(ROOT))
    elif dataset != "meps":
        protocol["hybrid_w_source"] = "fixed_config"

    payload = {"protocol": protocol, "candidates": candidates_out}
    (out_dir / "final_candidates_eval.json").write_text(
        json.dumps(payload, indent=2, default=float)
    )
    (out_dir / "f1_thresholds.json").write_text(
        json.dumps(f1_thresholds, indent=2, default=float)
    )
    print(f"\nWrote {out_dir / 'final_candidates_eval.json'}", flush=True)
    print(f"Wrote {out_dir / 'f1_thresholds.json'}", flush=True)


if __name__ == "__main__":
    main()

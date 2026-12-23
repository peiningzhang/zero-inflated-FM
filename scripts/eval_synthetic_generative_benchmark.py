#!/usr/bin/env python3
"""Synthetic pilot grid: classical + generative models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.meps_models import get_baseline_registry
from src.baselines.probability_calibration import fit_all_baseline_calibrators
from src.data.loaders import load_dataset
from src.data.synthetic import oracle_meta_from_x
from src.eval.synthetic_cell_runner import SyntheticCellRunner
from src.metrics.meps_unified import eval_sampling_metrics, fit_f1_threshold
from src.metrics.synthetic_oracle import eval_oracle_recovery


def cell_id(params: dict) -> str:
    return (
        f"z{params['zero_rate_scale']}_f{params['pos_family']}"
        f"_t{params['tail_heaviness']}_sx{int(params['sigma_x_dependent'])}"
    )


def _eval_baselines(x_train, y_train, x_val, y_val, x_test, y_test, meta_test, names, k, seed):
    registry = get_baseline_registry(skip_lgbm=True)
    rows = []
    labels_val = (y_val == 0).astype(np.float32)
    for name in names:
        if name not in registry:
            continue
        model = registry[name]
        model.fit(x_train, y_train)
        logits_val = model.raw_zero_logits(x_val)
        cal, _, method = fit_all_baseline_calibrators(logits_val, labels_val)
        model.set_calibrator(cal)
        thr, _ = fit_f1_threshold(model.predict_p0(x_val), y_val)
        samples = model.sample(x_test, k=k, seed=seed)
        p0 = model.predict_p0(x_test)
        m = eval_sampling_metrics(y_test, samples, p0, x_test, thr)
        m.update(eval_oracle_recovery(y_test, samples, p0, meta_test))
        rows.append({"model": name, "family": "baseline", "calibration": method, "metrics": {k2: float(v) for k2, v in m.items()}})
    return rows


def _eval_generative(
    runner: SyntheticCellRunner,
    models: list[str],
    x_val, y_val, x_test, y_test, meta_test,
    k, seed, w_dist,
    dist_steps: int = 20,
    blend_mode: str = "draw_split",
):
    rows = []
    for name in models:
        cell_resume = runner.cell_dir / "resume" / "checkpoint.pt"
        if name != "resume" and not (runner.cell_dir / "cond_residual" / "checkpoint.pt").exists():
            continue
        if name == "resume" and not cell_resume.exists():
            continue
        if name == "dist_ft" and not (runner.cell_dir / "dist_ft" / "checkpoint.pt").exists():
            continue
        if name == "hybrid" and not (runner.cell_dir / "dist_ft" / "checkpoint.pt").exists():
            continue

        if name == "hybrid":
            sampler = lambda x, k, seed, ds=dist_steps, bm=blend_mode: runner.sample_hybrid(
                x, k, seed, w_dist=w_dist, blend_mode=bm, dist_steps=ds,
            )
        else:
            sampler = getattr(runner, f"sample_{name}")
        samples, p0_val_arr = sampler(x_val, k=1, seed=seed)
        thr, _ = fit_f1_threshold(p0_val_arr, y_val)
        samples, p0 = sampler(x_test, k=k, seed=seed)
        m = eval_sampling_metrics(y_test, samples, p0, x_test, thr)
        m.update(eval_oracle_recovery(y_test, samples, p0, meta_test))
        rows.append({"model": name, "family": "generative", "metrics": {k2: float(v) for k2, v in m.items()}})
    return rows


def main() -> None:
    cfg_path = ROOT / "configs/synthetic_generative_benchmark.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    n = int(cfg["n_samples"])
    x_dim = int(cfg["x_dim"])
    seed = int(cfg["seed"])
    k = int(cfg.get("k", 200))
    eval_seed = int(cfg.get("eval_seed", 42))
    run_dir = ROOT / cfg["run_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cells_out = []
    for params in cfg["pilot_cells"]:
        cid = cell_id(params)
        print(f"=== {cid} ===", flush=True)
        loaded = load_dataset({
            "dataset": "synthetic",
            "n_samples": n,
            "x_dim": x_dim,
            "seed": seed,
            "synthetic_v2": params,
        })
        x_train, y_train = loaded["splits"]["train"]
        x_val, y_val = loaded["splits"]["val"]
        x_test, y_test = loaded["splits"]["test"]
        meta_test = oracle_meta_from_x(
            x_test,
            zero_rate_scale=float(params["zero_rate_scale"]),
            tail_heaviness=float(params["tail_heaviness"]),
            sigma_x_dependent=bool(params["sigma_x_dependent"]),
            pos_family=params["pos_family"],
        )

        baseline_rows = _eval_baselines(
            x_train, y_train, x_val, y_val, x_test, y_test, meta_test,
            cfg.get("baselines", []), k, eval_seed,
        )
        cell_dir = run_dir / "cells" / cid
        gen_rows = []
        if (cell_dir / "resume").exists():
            runner = SyntheticCellRunner(ROOT, cell_dir, device)
            gen_rows = _eval_generative(
                runner, cfg.get("generative", []), x_val, y_val, x_test, y_test, meta_test,
                k, eval_seed, float(cfg.get("w_dist_hybrid", 0.4)),
                dist_steps=int(cfg.get("dist_steps_hybrid", 20)),
                blend_mode=str(cfg.get("blend_mode_hybrid", "draw_split")),
            )

        cells_out.append({
            "cell_id": cid,
            **params,
            "test_zero_rate": float((y_test == 0).mean()),
            "models": baseline_rows + gen_rows,
        })

    payload = {"grid": cells_out, "protocol": {"k": k, "seed": seed, "phase": "pilot_9cell"}}
    out_path = run_dir / "synthetic_benchmark_with_generative.json"
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    _write_generative_summary(cells_out, run_dir / "summary_generative_table.md")
    print(f"Wrote {out_path}", flush=True)


def _write_generative_summary(cells: list, out: Path) -> None:
    lines = [
        "# Synthetic benchmark with generative models",
        "",
        "| Cell | Model | Family | RMSE | CRPS | Zero err | Pos.W | Pos KS | Tail q | Oracle cond mean err |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in cells:
        for m in cell["models"]:
            met = m["metrics"]
            lines.append(
                f"| {cell['cell_id']} | {m['model']} | {m.get('family', '?')} | "
                f"{met.get('mean_rmse', float('nan')):.3f} | "
                f"{met.get('sample_crps', float('nan')):.3f} | "
                f"{met.get('zero_mass_error_pooled', float('nan')):.4f} | "
                f"{met.get('positive_wasserstein', float('nan')):.3f} | "
                f"{met.get('positive_ks', float('nan')):.4f} | "
                f"{met.get('positive_tail_quantile_error', float('nan')):.3f} | "
                f"{met.get('oracle_cond_mean_err', float('nan')):.4f} |"
            )
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

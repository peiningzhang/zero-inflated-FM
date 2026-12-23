#!/usr/bin/env python3
"""Synthetic benchmark grid: oracle recovery + baseline comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.meps_models import get_baseline_registry
from src.data.synthetic import generate_synthetic_v2, oracle_meta_from_x, split_data
from src.metrics.meps_unified import eval_sampling_metrics, fit_f1_threshold
from src.metrics.synthetic_oracle import eval_oracle_recovery

METRIC_KEYS = (
    "mean_rmse",
    "sample_crps",
    "positive_wasserstein",
    "positive_tail_quantile_error",
    "oracle_zero_mass_error",
    "oracle_pos_wasserstein",
    "oracle_pos_ks",
)


def _eval_cell(
    x_train, y_train, x_val, y_val, x_test, y_test, meta_test,
    baseline_names: list[str],
    k: int,
    seed: int,
) -> list[dict]:
    registry = get_baseline_registry(skip_lgbm=True)
    rows = []
    for name in baseline_names:
        if name not in registry:
            continue
        model = registry[name]
        model.fit(x_train, y_train)
        p0_val = model.predict_p0(x_val)
        thr, _ = fit_f1_threshold(p0_val, y_val)
        samples = model.sample(x_test, k=k, seed=seed)
        p0_test = model.predict_p0(x_test)
        m = eval_sampling_metrics(y_test, samples, p0_test, x_test, thr)
        m.update(eval_oracle_recovery(y_test, samples, p0_test, meta_test))
        rows.append({"model": name, "metrics": {k2: float(v) for k2, v in m.items()}})
    return rows


def main() -> None:
    cfg_path = ROOT / "configs" / "synthetic_benchmark_grid.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    n = int(cfg["n_samples"])
    x_dim = int(cfg["x_dim"])
    seed = int(cfg["seed"])
    k = int(cfg.get("k", 200))
    eval_seed = int(cfg.get("eval_seed", 42))
    baselines = cfg.get("baselines", ["tweedie", "two_part_lognormal"])
    run_dir = ROOT / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)

    cells = []
    for zscale in cfg.get("zero_rate_scales", [1.0]):
        for family in cfg.get("pos_families", ["lognormal"]):
            for tail in cfg.get("tail_heaviness", [0.4]):
                for sx in cfg.get("sigma_x_dependent", [False]):
                    cell_id = f"z{zscale}_f{family}_t{tail}_sx{int(sx)}"
                    x, y, _meta = generate_synthetic_v2(
                        n, x_dim=x_dim, seed=seed,
                        zero_rate_scale=float(zscale),
                        pos_family=family,
                        tail_heaviness=float(tail),
                        sigma_x_dependent=bool(sx),
                    )
                    splits = split_data(x, y, seed=seed)
                    x_train, y_train = splits["train"]
                    x_val, y_val = splits["val"]
                    x_test, y_test = splits["test"]
                    meta_test = oracle_meta_from_x(
                        x_test,
                        zero_rate_scale=float(zscale),
                        tail_heaviness=float(tail),
                        sigma_x_dependent=bool(sx),
                        pos_family=family,
                    )

                    print(f"=== {cell_id} zero_rate={float((y_test==0).mean()):.3f} ===", flush=True)
                    rows = _eval_cell(
                        x_train, y_train, x_val, y_val, x_test, y_test, meta_test,
                        baselines, k, eval_seed,
                    )
                    cells.append({
                        "cell_id": cell_id,
                        "zero_rate_scale": zscale,
                        "pos_family": family,
                        "tail_heaviness": tail,
                        "sigma_x_dependent": sx,
                        "test_zero_rate": float((y_test == 0).mean()),
                        "models": rows,
                    })

    payload = {"grid": cells, "protocol": {"n": n, "k": k, "seed": seed}}
    out_path = run_dir / "synthetic_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    _write_summary_md(cells, run_dir / "summary_table.md")
    print(f"Wrote {out_path}", flush=True)


def _write_summary_md(cells: list, out: Path) -> None:
    lines = [
        "# Synthetic benchmark summary",
        "",
        "| Cell | Model | RMSE | CRPS | Oracle zero err | Pos.W oracle |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cell in cells:
        for m in cell["models"]:
            met = m["metrics"]
            lines.append(
                f"| {cell['cell_id']} | {m['model']} | "
                f"{met.get('mean_rmse', float('nan')):.0f} | "
                f"{met.get('sample_crps', float('nan')):.1f} | "
                f"{met.get('oracle_zero_mass_error', float('nan')):.4f} | "
                f"{met.get('oracle_pos_wasserstein', float('nan')):.3f} |"
            )
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

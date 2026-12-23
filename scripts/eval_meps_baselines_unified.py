#!/usr/bin/env python3
"""Unified MEPS classical baseline evaluation (same split/metrics as generative eval)."""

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

from src.baselines.meps_models import get_baseline_registry
from src.baselines.probability_calibration import fit_all_baseline_calibrators
from src.data.loaders import load_dataset
from src.data.meps import prepare_meps_arrays
from src.metrics.meps_unified import eval_sampling_metrics, fit_f1_threshold

ZERO_KEYS = (
    "gate_brier",
    "gate_roc_auc",
    "gate_pr_auc",
    "gate_f1",
    "zero_mass_error_pooled",
    "subgroup_zero_mass_error",
    "zero_log_loss",
    "p0_pred_gate",
    "p0_true",
)


def _serialize_metrics(m: dict) -> dict:
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating))}


def _eval_model(
    model,
    y_val,
    y_test,
    x_val,
    x_test,
    k: int,
    seed: int,
    train_sec: float,
    use_calibration: bool,
    cal_dir: Path | None,
    model_id: str,
) -> dict:
    labels_val = (y_val == 0).astype(np.float32)

    if use_calibration:
        logits_val = model.raw_zero_logits(x_val)
        calibrator, brier_scores, method = fit_all_baseline_calibrators(logits_val, labels_val)
        model.set_calibrator(calibrator)
        if cal_dir is not None:
            calibrator.save(cal_dir / f"{model_id}.json")
    else:
        model.set_calibrator(None)
        brier_scores, method = {}, "none"

    p0_val_raw = model.predict_p0(x_val, calibrated=False)
    p0_test_raw = model.predict_p0(x_test, calibrated=False)
    p0_val = model.predict_p0(x_val, calibrated=use_calibration)
    p0_test = model.predict_p0(x_test, calibrated=use_calibration)
    samples_test = model.sample(x_test, k=k, seed=seed)

    thr_raw, f1_val_raw = fit_f1_threshold(p0_val_raw, y_val)
    thr, f1_val = fit_f1_threshold(p0_val, y_val)

    t0 = time.perf_counter()
    m_before = eval_sampling_metrics(y_test, samples_test, p0_test_raw, x_test, thr_raw)
    m_after = eval_sampling_metrics(y_test, samples_test, p0_test, x_test, thr)
    m_after["train_time_sec"] = train_sec
    m_after["eval_time_sec"] = time.perf_counter() - t0

    return {
        "metrics_before_calibration": _serialize_metrics(m_before),
        "metrics_after_calibration": _serialize_metrics(m_after),
        "metrics": _serialize_metrics(m_after),
        "zero_metrics_before": {k: m_before[k] for k in ZERO_KEYS if k in m_before},
        "zero_metrics_after": {k: m_after[k] for k in ZERO_KEYS if k in m_after},
        "calibration_method": method if use_calibration else "none",
        "calibration_brier_scores": {k: float(v) for k, v in brier_scores.items()},
        "f1_threshold": thr,
        "f1_threshold_raw": thr_raw,
        "val_gate_f1": f1_val,
        "val_gate_f1_raw": f1_val_raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true", help="Fit val calibration on zero gate")
    parser.add_argument("--config", type=Path, default=Path("configs/meps_baselines.yaml"))
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    k = int(cfg.get("k", 200))
    eval_seed = int(cfg.get("eval_seed", 42))
    models = cfg.get("models")
    use_cal = args.calibrate or cfg.get("calibrate", True)

    dataset = cfg.get("dataset", "meps")
    if dataset == "meps" and "dataset" not in cfg:
        data = prepare_meps_arrays(seed=seed, max_samples=cfg.get("max_samples"))
        x_train, y_train = data["train"]
        x_val, y_val = data["val"]
        x_test, y_test = data["test"]
    else:
        loaded = load_dataset({**cfg, "dataset": dataset, "seed": seed})
        x_train, y_train = loaded["splits"]["train"]
        x_val, y_val = loaded["splits"]["val"]
        x_test, y_test = loaded["splits"]["test"]

    zr_test = float((y_test == 0).mean())
    expected_zr = cfg.get("expected_test_zero_rate")
    if expected_zr is not None:
        if abs(zr_test - float(expected_zr)) > 1e-4:
            raise RuntimeError(
                f"{dataset} test zero_rate={zr_test:.6f} != expected {expected_zr} (seed={seed})."
            )
    elif dataset == "meps":
        if abs(zr_test - 0.15780089153046062) > 1e-4:
            raise RuntimeError(
                f"MEPS test zero_rate={zr_test:.6f} != expected 0.157801 (seed={seed})."
            )

    run_dir = ROOT / cfg["run_dir"]
    cal_dir = run_dir / "calibrations" if use_cal else None
    if cal_dir:
        cal_dir.mkdir(parents=True, exist_ok=True)

    registry = get_baseline_registry()
    results = []
    for name in (models or list(registry.keys())):
        if name not in registry:
            continue
        model = registry[name]
        t0 = time.perf_counter()
        model.fit(x_train, y_train)
        train_sec = time.perf_counter() - t0

        out = _eval_model(
            model, y_val, y_test, x_val, x_test, k, eval_seed, train_sec,
            use_cal, cal_dir, name,
        )
        m = out["metrics"]
        zb = out["zero_metrics_before"]
        za = out["zero_metrics_after"]
        results.append({
            "id": name,
            "name": name.replace("_", " "),
            "family": "baseline",
            "k": k,
            "eval_seed": eval_seed,
            **out,
        })
        print(
            f"{name}: RMSE={m['mean_rmse']:.0f} "
            f"zero_err {zb.get('zero_mass_error_pooled', float('nan')):.4f}"
            f"->{za.get('zero_mass_error_pooled', float('nan')):.4f} "
            f"cal={out['calibration_method']}",
            flush=True,
        )

    payload = {
        "protocol": {
            "dataset": dataset if dataset != "meps" else "meps_hc243",
            "seed": seed,
            "k": k,
            "eval_seed": eval_seed,
            "f1_threshold_split": "validation",
            "zero_score": "logistic p0(x) + val calibration" if use_cal else "logistic p0(x)",
            "calibrated": use_cal,
        },
        "baselines": results,
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "baseline_unified_eval.json"
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

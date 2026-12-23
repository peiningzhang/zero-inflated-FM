#!/usr/bin/env python3
"""Evaluate ZI-TabCascade — K=100 primary protocol + full metric table."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.metrics.multi_sample import compute_multisample_metrics
from src.zi_tabcascade.bucket_diag import run_bucket_diagnostics
from src.zi_tabcascade.gate_fm_diag import sample_multisample
from src.zi_tabcascade.model import ConditionalCascade, _xy
from src.zi_tabcascade.tail_calibration import TailCalibration
from src.zi_tabcascade.zifm_positive_fm import ZifmPositiveFM
from src.zifm.frozen_sampler import FrozenZIFMSampler

FIG_DIR = ROOT / "runs/figures/zi_tabcascade"


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--k-values", type=int, nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-bucket-diag", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)

    dev_name = cfg.get("device", "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)
    run_dir = ROOT / (args.checkpoint or cfg["run_dir"])
    k_primary = int(cfg.get("eval_k", 100))
    k_values = args.k_values or cfg.get("k_values") or [k_primary]
    steps = int(cfg.get("sample_steps", 50))

    loaded = load_dataset(cfg)
    splits = loaded["splits"]
    x_test, y_test = _xy(splits["test"])
    y_test = y_test.reshape(-1)

    model = ConditionalCascade.load(run_dir, device=device, cfg=cfg)
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=device)
    sample_gate = str(cfg.get("sample_gate", "lowres"))
    zifm_sampler = None
    if sample_gate == "zifm":
        if not isinstance(model.highres, ZifmPositiveFM):
            raise TypeError("sample_gate=zifm requires highres_backend=zifm")
        cal_path = ROOT / cfg.get("zifm_calibration", "runs/meps_zifm_resume/gate_calibration.json")
        zifm_sampler = FrozenZIFMSampler.from_run(
            ROOT,
            ROOT / cfg.get("zifm_gate_config", "configs/meps_zifm_resume.yaml"),
            ROOT / cfg.get("zifm_gate_checkpoint", "runs/meps_zifm_resume/checkpoint.pt"),
            device,
            cal_path if cal_path.exists() else None,
        )

    eval_out = ROOT / cfg.get("eval_run_dir", cfg["run_dir"])
    eval_out.mkdir(parents=True, exist_ok=True)

    tail_cal = None
    tail_cal_path = cfg.get("tail_calibration")
    if tail_cal_path:
        tp = ROOT / tail_cal_path
        if not tp.exists() and (eval_out / "tail_calibration.json").exists():
            tp = eval_out / "tail_calibration.json"
        if tp.exists():
            tail_cal = TailCalibration.load(tp)
            print(f"tail calibration: inference_scale={tail_cal.inference_tail_scale} mult={tail_cal.positive_multiplier}")

    results = {
        "stage": model.stage,
        "run_dir": str(run_dir),
        "eval_run_dir": str(eval_out),
        "sample_gate": sample_gate,
        "velocity_checkpoint": str(run_dir),
        "sample_steps": steps,
        "by_k": {},
    }

    for k in k_values:
        k_int = int(k)
        t0 = time.perf_counter()
        if sample_gate == "zifm":
            samples, smeta = sample_multisample(
                model,
                x_test,
                None,
                k=k_int,
                steps=steps,
                mode="zifm_gate",
                zifm=zifm_sampler,
                tail_cal=tail_cal,
            )
            gate_p0 = smeta.get("gate_p0")
        else:
            samples = model.sample(x_test, k=k_int, steps=steps)
            gate_p0 = None
            if model.zero_aux is not None:
                gate_p0 = model.zero_aux.prob_zero(model.encode(xt)).cpu().numpy()
        elapsed = time.perf_counter() - t0

        metrics = compute_multisample_metrics(y_test, samples, gate_p0=gate_p0, x=x_test)
        metrics["total_sampling_sec"] = elapsed
        metrics["sec_per_draw"] = elapsed / (len(y_test) * k_int)
        metrics["nfe_per_draw"] = float(steps)
        metrics["total_nfe"] = float(steps * len(y_test) * k_int)
        results["by_k"][str(k_int)] = metrics
        print(
            f"K={k_int}: RMSE={metrics['mean_rmse']:.0f} MAE={metrics['mean_mae']:.0f} "
            f"zero_pool={metrics['zero_mass_error_pooled']:.4f} "
            f"zero_sg={metrics['subgroup_zero_mass_error']:.4f} "
            f"pos_w={metrics['positive_wasserstein']:.1f} "
            f"tail_q={metrics['positive_tail_quantile_error']:.1f} "
            f"brier={metrics.get('zero_brier_per_unit', float('nan')):.4f}"
        )

    for k in k_values:
        (eval_out / f"metrics_k{int(k)}.json").write_text(
            json.dumps(results["by_k"][str(int(k))], indent=2)
        )

    k100_key = str(k_primary)
    if k100_key in results["by_k"]:
        primary = dict(results["by_k"][k100_key])
        primary["stage"] = model.stage
        primary["run_dir"] = str(run_dir)
        primary["eval_run_dir"] = str(eval_out)
        primary["sample_gate"] = sample_gate
        (eval_out / "metrics_k100.json").write_text(json.dumps(primary, indent=2))

    multi_k = len(k_values) > 1
    if multi_k:
        out_path = args.out or (eval_out / "multisample_by_k.json")
        payload = results
    else:
        out_path = args.out or (eval_out / "multisample_metrics.json")
        payload = dict(results["by_k"][str(k_values[0])])
        payload["stage"] = model.stage
        payload["run_dir"] = str(run_dir)
        payload["eval_run_dir"] = str(eval_out)
        payload["sample_gate"] = sample_gate

    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")

    if not args.skip_bucket_diag and sample_gate == "lowres" and k100_key in results["by_k"]:
        run_bucket_diagnostics(
            model, x_test, y_test, k=k_primary, steps=steps,
            out_dir=eval_out, fig_dir=FIG_DIR,
        )
        print(f"Wrote bucket diagnostics to {eval_out / 'bucket_calibration.json'}")


if __name__ == "__main__":
    main()

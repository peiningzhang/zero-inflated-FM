#!/usr/bin/env python3
"""Gate / positive-FM diagnostics: oracle gate, ZIFM gate, positive-only, transform audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.zi_tabcascade.gate_fm_diag import run_gate_fm_diagnostic, summarize_mode_table
from src.zi_tabcascade.model import ConditionalCascade, _xy
from src.zifm.frozen_sampler import FrozenZIFMSampler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--zifm-config", type=Path, default=Path("configs/meps_zifm_resume.yaml"))
    parser.add_argument("--zifm-checkpoint", type=Path, default=Path("runs/meps_zifm_resume/checkpoint.pt"))
    parser.add_argument(
        "--zifm-calibration",
        type=Path,
        default=Path("runs/meps_zifm_resume/gate_calibration.json"),
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "cascade_lowres",
            "oracle_gate",
            "zifm_gate",
            "positive_only",
            "zifm_baseline",
        ],
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    dev_name = cfg.get("device", "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)

    run_dir = ROOT / (args.checkpoint or cfg["run_dir"])
    k = int(args.k or cfg.get("eval_k", 100))
    steps = int(args.sample_steps or cfg.get("sample_steps", 50))

    loaded = load_dataset(cfg)
    x_test, y_test = _xy(loaded["splits"]["test"])
    y_test = y_test.reshape(-1)

    model = ConditionalCascade.load(run_dir, device=device, cfg=cfg)
    zifm = FrozenZIFMSampler.from_run(
        ROOT,
        ROOT / args.zifm_config,
        ROOT / args.zifm_checkpoint,
        device,
        ROOT / args.zifm_calibration if args.zifm_calibration.exists() else None,
    )

    report = run_gate_fm_diagnostic(
        model,
        x_test,
        y_test,
        k=k,
        steps=steps,
        zifm=zifm,
        modes=args.modes,  # type: ignore[arg-type]
    )
    report["run_dir"] = str(run_dir)
    report["config"] = str(args.config)

    out_path = args.out or (run_dir / f"gate_fm_diag_k{k}.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(summarize_mode_table(report))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

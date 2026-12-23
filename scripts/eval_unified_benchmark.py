#!/usr/bin/env python3
"""Dataset-agnostic unified benchmark CLI (precip / synthetic baselines)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.unified_benchmark import run_precip_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["precip"], default="precip")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    if args.dataset == "precip":
        cfg_path = args.config or ROOT / "configs" / "precip_benchmark.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        results = run_precip_benchmark(ROOT, cfg)
        out_dir = ROOT / cfg.get("run_dir", "runs/precip_benchmark")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "precip_eval.json"
        out_path.write_text(json.dumps(results, indent=2, default=float))
        _write_precip_table(results, out_dir / "precip_table.md")
        print(f"Wrote {out_path}", flush=True)


def _write_precip_table(results: dict, out: Path) -> None:
    lines = [
        "# Precip benchmark (temperature-derived proxy)",
        "",
        "| Model | Family | RMSE | MAE | CRPS | Pos.W | Coverage 90 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for block, family in [("baselines", "baseline"), ("generative", "generative")]:
        for entry in results.get(block, []):
            if block == "generative":
                ac = entry.get("across_seed", {})
                rmse = ac.get("mean_rmse", {}).get("mean")
                mae = ac.get("mean_mae", {}).get("mean")
                crps = ac.get("sample_crps", {}).get("mean")
                posw = ac.get("positive_wasserstein", {}).get("mean")
                cov = ac.get("coverage_90", {}).get("mean")
            else:
                m = entry["metrics"]
                rmse, mae = m.get("mean_rmse"), m.get("mean_mae")
                crps = m.get("sample_crps")
                posw = m.get("positive_wasserstein")
                cov = m.get("coverage_90")
            lines.append(
                f"| {entry.get('name', entry['id'])} | {family} | "
                f"{rmse:.3f} | {mae:.3f} | {crps:.3f} | {posw:.3f} | {cov:.3f} |"
                if rmse is not None else f"| {entry['id']} | {family} | — | — | — | — | — |"
            )
    lines.append("")
    lines.append("Note: target is a zero-inflated rainfall proxy from temperature drops, not gauge data.")
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

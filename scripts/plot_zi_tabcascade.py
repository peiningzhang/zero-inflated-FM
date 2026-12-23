#!/usr/bin/env python3
"""Figures for ZI-TabCascade MEPS runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.zi_tabcascade.model import ConditionalCascade, _xy

FIG_DIR = ROOT / "runs/figures/zi_tabcascade"
STAGES = [
    ("1a", "configs/zi_tc_meps_1a.yaml", "runs/zi_tabcascade/meps_1a"),
    ("1b", "configs/zi_tc_meps_1b.yaml", "runs/zi_tabcascade/meps_1b"),
    ("2", "configs/zi_tc_meps_2.yaml", "runs/zi_tabcascade/meps_2"),
]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for label, cfg_path, run_dir in STAGES:
        mpath = ROOT / run_dir / "multisample_metrics.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text())
        rows.append((label, m))
        with open(ROOT / cfg_path) as f:
            cfg = yaml.safe_load(f)
        if not (ROOT / run_dir / "checkpoint.pt").exists():
            continue
        loaded = load_dataset(cfg)
        x_test, y_test = _xy(loaded["splits"]["test"])
        y_test = y_test.reshape(-1)
        model = ConditionalCascade.load(ROOT / run_dir, device=device)
        k = min(int(cfg.get("eval_k", 50)), 30)
        samples = model.sample(x_test, k=k, steps=int(cfg.get("sample_steps", 50)))

        plt.figure(figsize=(5, 4))
        p0_true = (y_test <= 0).mean()
        p0_pred = (samples <= 0).mean()
        plt.bar(["true", "pred"], [p0_true, p0_pred])
        plt.title(f"ZI-TabCascade stage {label} zero mass")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"zero_mass_{label}.png", dpi=150)
        plt.close()

        pos_t = y_test[y_test > 0]
        pos_s = samples.ravel()
        pos_s = pos_s[pos_s > 0]
        if len(pos_t) > 10 and len(pos_s) > 10:
            plt.figure(figsize=(5, 4))
            qs = np.linspace(0.01, 0.99, 50)
            plt.plot(np.quantile(pos_t, qs), np.quantile(pos_s, qs), "o", ms=3)
            mx = max(pos_t.max(), np.quantile(pos_s, 0.99))
            plt.plot([0, mx], [0, mx], "k--", lw=1)
            plt.xlabel("true quantile")
            plt.ylabel("sample quantile")
            plt.title(f"Positive QQ stage {label}")
            plt.tight_layout()
            plt.savefig(FIG_DIR / f"pos_qq_{label}.png", dpi=150)
            plt.close()

    if rows:
        labels = [r[0] for r in rows]
        rmses = [r[1]["mean_rmse"] for r in rows]
        plt.figure(figsize=(6, 4))
        plt.bar(labels, rmses)
        plt.axhline(26000, color="r", ls="--", label="KNN gate")
        plt.axhline(23563, color="g", ls="--", label="ZIFM resume")
        plt.ylabel("mean RMSE")
        plt.legend()
        plt.title("ZI-TabCascade stages vs gates")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "rmse_comparison.png", dpi=150)
        plt.close()
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

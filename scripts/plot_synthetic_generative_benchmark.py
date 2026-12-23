#!/usr/bin/env python3
"""Heatmap: classical vs generative oracle recovery."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    path = ROOT / "runs/synthetic_benchmark/synthetic_benchmark_with_generative.json"
    if not path.exists():
        print(f"Missing {path}")
        sys.exit(1)
    data = json.loads(path.read_text())
    out_dir = ROOT / "runs/figures/synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = sorted({c["cell_id"] for c in data["grid"]})
    models = ["two_part_lognormal", "cond_residual", "dist_ft", "hybrid"]
    mat = np.full((len(models), len(cells)), np.nan)
    for j, cid in enumerate(cells):
        cell = next(c for c in data["grid"] if c["cell_id"] == cid)
        for m in cell["models"]:
            if m["model"] in models:
                i = models.index(m["model"])
                mat[i, j] = m["metrics"].get("positive_wasserstein", np.nan)

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(cells)), cells, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(models)), models)
    ax.set_title("Pos.Wasserstein: classical vs generative")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "recovery_classical_vs_generative.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {out_dir / 'recovery_classical_vs_generative.png'}")


if __name__ == "__main__":
    main()

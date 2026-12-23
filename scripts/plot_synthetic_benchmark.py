#!/usr/bin/env python3
"""Recovery heatmaps from synthetic_benchmark.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    path = ROOT / "runs/synthetic_benchmark/synthetic_benchmark.json"
    if not path.exists():
        print(f"Missing {path}")
        sys.exit(1)
    data = json.loads(path.read_text())
    out_dir = ROOT / "runs/figures/synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = "two_part_lognormal"
    tails = sorted({c["tail_heaviness"] for c in data["grid"]})
    families = sorted({c["pos_family"] for c in data["grid"]})
    mat = np.full((len(families), len(tails)), np.nan)
    for i, fam in enumerate(families):
        for j, tail in enumerate(tails):
            for cell in data["grid"]:
                if cell["pos_family"] != fam or cell["tail_heaviness"] != tail:
                    continue
                if not cell["sigma_x_dependent"]:
                    continue
                for m in cell["models"]:
                    if m["model"] == model:
                        mat[i, j] = m["metrics"].get("oracle_pos_wasserstein", np.nan)

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(tails)), [str(t) for t in tails])
    ax.set_yticks(range(len(families)), families)
    ax.set_xlabel("tail_heaviness")
    ax.set_ylabel("pos_family")
    ax.set_title(f"Oracle pos Wasserstein ({model}, sigma_x_dep)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "recovery_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {out_dir / 'recovery_heatmap.png'}")


if __name__ == "__main__":
    main()

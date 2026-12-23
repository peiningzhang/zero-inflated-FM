"""Pareto frontier for MEPS model trade-offs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


def compute_pareto_frontier(
    rows: list[dict],
    objectives: tuple[str, ...] = ("mean_rmse", "positive_wasserstein", "positive_tail_quantile_error"),
    id_key: str = "id",
) -> list[str]:
    """
    Return ids of non-dominated models (all objectives minimized).
    Missing values treated as dominated.
    """
    valid = []
    for r in rows:
        vals = []
        ok = True
        for obj in objectives:
            v = r.get(obj)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                ok = False
                break
            vals.append(float(v))
        if ok:
            valid.append((r[id_key], np.array(vals)))

    frontier: list[str] = []
    for i, (id_i, v_i) in enumerate(valid):
        dominated = False
        for j, (_, v_j) in enumerate(valid):
            if i == j:
                continue
            if np.all(v_j <= v_i) and np.any(v_j < v_i):
                dominated = True
                break
        if not dominated:
            frontier.append(id_i)
    return frontier


def plot_pareto_rmse_posw_tail(
    rows: list[dict],
    out: Path,
    id_key: str = "id",
    label_key: str = "name",
) -> list[str]:
    """2D projection: RMSE vs Pos.W with tail q as marker size; highlight frontier."""
    frontier = compute_pareto_frontier(rows)
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        rmse = r.get("mean_rmse")
        posw = r.get("positive_wasserstein")
        tail = r.get("positive_tail_quantile_error")
        if rmse is None or posw is None:
            continue
        rid = r[id_key]
        label = r.get(label_key, rid)
        size = 30 + 0.02 * float(tail) if tail and np.isfinite(tail) else 40
        color = "#c0392b" if rid in frontier else "#3498db"
        marker = "*" if rid in frontier else "o"
        ax.scatter(rmse, posw, s=size, c=color, marker=marker, alpha=0.85, edgecolors="k", lw=0.5)
        ax.annotate(label[:18], (rmse, posw), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("RMSE (lower better)")
    ax.set_ylabel("Pos.Wasserstein (lower better)")
    ax.set_title("Pareto: point vs distribution (★ = non-dominated)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return frontier


def plot_pareto_rmse_crps_posw(
    rows: list[dict],
    out: Path,
    id_key: str = "id",
    label_key: str = "name",
) -> list[str]:
    """RMSE vs CRPS vs Pos.W — secondary Pareto view."""
    frontier = compute_pareto_frontier(
        rows, objectives=("mean_rmse", "sample_crps", "positive_wasserstein")
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        rmse = r.get("mean_rmse")
        crps = r.get("sample_crps")
        if rmse is None or crps is None:
            continue
        rid = r[id_key]
        label = r.get(label_key, rid)
        color = "#c0392b" if rid in frontier else "#3498db"
        marker = "*" if rid in frontier else "o"
        ax.scatter(rmse, crps, s=50, c=color, marker=marker, alpha=0.85, edgecolors="k", lw=0.5)
        ax.annotate(label[:18], (rmse, crps), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("RMSE (lower better)")
    ax.set_ylabel("CRPS (lower better)")
    ax.set_title("Pareto: RMSE vs CRPS (★ = non-dominated)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return frontier

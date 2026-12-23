"""Plots for MEPS final candidate diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_zero_gate_reliability(
    p0_by_name: dict[str, np.ndarray],
    y: np.ndarray,
    out: Path,
    n_bins: int = 15,
) -> None:
    y = np.asarray(y).reshape(-1)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p0 in p0_by_name.items():
        p0 = np.asarray(p0).reshape(-1)
        bins = np.linspace(0, 1, n_bins + 1)
        centers, rates = [], []
        for i in range(n_bins):
            m = (p0 >= bins[i]) & (p0 < bins[i + 1])
            if m.sum() < 5:
                continue
            centers.append(0.5 * (bins[i] + bins[i + 1]))
            rates.append(float((y[m] == 0).mean()))
        ax.plot(centers, rates, "o-", label=name, ms=5)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted P(Y=0 | X)  [gate p0]")
    ax.set_ylabel("Empirical P(Y=0)")
    ax.set_title("Zero-gate reliability (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_positive_density_log1p(
    y_true: np.ndarray,
    samples_by_name: dict[str, np.ndarray],
    out: Path,
) -> None:
    y_true = np.asarray(y_true).reshape(-1)
    fig, ax = plt.subplots(figsize=(7, 4))
    pos_t = y_true[y_true > 0]
    ax.hist(np.log1p(pos_t), bins=60, density=True, alpha=0.35, label="true Y>0", color="black")
    for name, samp in samples_by_name.items():
        flat = samp.reshape(-1)
        pos_s = flat[flat > 0]
        if len(pos_s) > 10:
            ax.hist(
                np.log1p(pos_s),
                bins=60,
                density=True,
                alpha=0.3,
                histtype="step",
                lw=2,
                label=name,
            )
    ax.set_xlabel("log(1 + expenditure)")
    ax.set_ylabel("density")
    ax.set_title("Positive expenditure (test, seed=42)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_positive_qq(
    y_true: np.ndarray,
    samples_flat: np.ndarray,
    out: Path,
    title: str = "",
) -> None:
    y_true = np.asarray(y_true).reshape(-1)
    pos_t = np.sort(y_true[y_true > 0])
    pos_s = np.sort(samples_flat[samples_flat > 0])
    if len(pos_t) < 20 or len(pos_s) < 20:
        return
    n = min(len(pos_t), len(pos_s), 5000)
    qt = pos_t[-n:]
    qs = np.sort(np.random.choice(pos_s, n, replace=False)) if len(pos_s) > n else np.sort(pos_s)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(qt, qs, s=3, alpha=0.35)
    lim = max(qt.max(), qs.max())
    ax.plot([0, lim], [0, lim], "r--", lw=1)
    ax.set_xlabel("True positive expenditure (high quantiles)")
    ax.set_ylabel("Sampled positive expenditure")
    ax.set_title(title or "Positive tail QQ")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_rmse_vs_k(eval_json: Path, out: Path) -> None:
    data = json.loads(eval_json.read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    for cand in data["candidates"]:
        sweep = cand.get("k_sweep_test", {})
        if not sweep:
            continue
        ks, means, stds = [], [], []
        for k in sorted(sweep.keys(), key=int):
            ks.append(int(k))
            means.append(sweep[k]["mean_rmse_mean"])
            stds.append(sweep[k]["mean_rmse_std"])
        ax.errorbar(ks, means, yerr=stds, fmt="o-", capsize=3, label=cand["name"])
    ax.set_xlabel("K")
    ax.set_ylabel("Mean RMSE (test)")
    ax.set_title("RMSE vs K (5-seed mean ± std)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_tail_quantile_curves(
    y_true: np.ndarray,
    samples: np.ndarray,
    out: Path,
    title: str = "",
) -> None:
    y_true = np.asarray(y_true).reshape(-1)
    levels = np.linspace(0.5, 0.99, 20)
    per_unit = []
    marg = []
    flat = samples.reshape(-1)
    for a in levels:
        per_unit.append(float(np.mean(np.abs(np.quantile(samples, a, axis=1) - y_true))))
        marg.append(abs(float(np.quantile(flat, a)) - float(np.quantile(y_true, a))))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(levels, per_unit, "o-", label="mean |q̂α − Y|")
    ax.plot(levels, marg, "s-", label="marginal |Qα(sample) − Qα(data)|")
    ax.set_xlabel("quantile α")
    ax.set_ylabel("error")
    ax.set_title(title or "Quantile error vs α")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def build_runtime_table(eval_json: Path, out_md: Path) -> None:
    data = json.loads(eval_json.read_text())
    lines = [
        "# Runtime / NFE (K=200 main eval)",
        "",
        "| Candidate | NFE/draw | sec/draw (mean±std) | total sec (mean±std) |",
        "|---|---:|---:|---:|",
    ]
    for cand in data["candidates"]:
        ac = cand.get("across_seed_test", {})
        nfe = cand.get("per_seed_test", [{}])[0].get("nfe_per_draw", float("nan"))
        spd = ac.get("sec_per_draw", {})
        ts = ac.get("sampling_sec", {})
        lines.append(
            f"| {cand['name']} | {nfe:.1f} | "
            f"{spd.get('mean', float('nan')):.2e} ± {spd.get('std', 0):.2e} | "
            f"{ts.get('mean', float('nan')):.1f} ± {ts.get('std', 0):.1f} |"
        )
    out_md.write_text("\n".join(lines) + "\n")

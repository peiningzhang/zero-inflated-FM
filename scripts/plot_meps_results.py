#!/usr/bin/env python3
"""Paper-style MEPS diagnostic plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy import stats
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.models.mlp import VelocityMLP, ZeroGateMLP
from src.zifm.flow import gate_prob_zero, sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration

FIG_DIR = ROOT / "runs/figures"
TWEEDIE_RMSE = 23609.67

TRIALS = [
    ("e120_tail20 (best dist.)", "configs/meps_zifm_best.yaml", "runs/sweep_meps/e120_tail20"),
    ("e200_h512 (best RMSE sweep)", "configs/meps_rank2.yaml", "runs/sweep_meps/e200_h512_lg15_lc15"),
]


def load_trial(cfg_path: Path, run_dir: Path, device):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    loaded = load_dataset(cfg)
    x_test, y_test = loaded["splits"]["test"]
    hidden = int(cfg.get("hidden", 128))
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=True)
    gate = ZeroGateMLP(loaded["x_dim"], hidden).to(device)
    velocity = VelocityMLP(loaded["x_dim"], hidden).to(device)
    gate.load_state_dict(ckpt["gate"])
    velocity.load_state_dict(ckpt["velocity"])
    cal = None
    cal_path = run_dir / "gate_calibration.json"
    if cal_path.exists():
        cal = GateCalibration.load(cal_path)
    return cfg, gate, velocity, cal, x_test, y_test, torch.from_numpy(x_test).to(device)


def plot_zero_calibration(p0_list, y_test, labels, out: Path) -> None:
    y_test = np.asarray(y_test).reshape(-1)
    fig, ax = plt.subplots(figsize=(5, 5))
    n_bins = 15
    for p0, name, use_cal in zip(p0_list, labels, [False, True] if len(p0_list) > 1 else [True]):
        bins = np.linspace(0, 1, n_bins + 1)
        centers, rates = [], []
        for i in range(n_bins):
            m = (p0 >= bins[i]) & (p0 < bins[i + 1])
            if m.sum() < 5:
                continue
            centers.append(0.5 * (bins[i] + bins[i + 1]))
            rates.append(float((y_test[m] <= 0).mean()))
        ax.plot(centers, rates, "o-", label=name, ms=6)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted P(Y=0 | X)")
    ax.set_ylabel("Empirical zero rate")
    ax.set_title("Zero calibration (reliability)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_positive_density(y_true, samples_dict, out: Path) -> None:
    y_true = np.asarray(y_true).reshape(-1)
    fig, ax = plt.subplots(figsize=(6, 4))
    pos_t = y_true[y_true > 0]
    ax.hist(np.log1p(pos_t), bins=60, density=True, alpha=0.4, label="true Y>0", color="black")
    for name, samp in samples_dict.items():
        flat = samp.reshape(-1)
        pos_s = flat[flat > 0]
        if len(pos_s) > 10:
            ax.hist(np.log1p(pos_s), bins=60, density=True, alpha=0.35, histtype="step", lw=2, label=name)
    ax.set_xlabel("log(1 + expenditure)")
    ax.set_ylabel("density")
    ax.set_title("Positive expenditure distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_tail_qq(y_true, samples_flat, out: Path) -> None:
    y_true = np.asarray(y_true).reshape(-1)
    pos_t = np.sort(y_true[y_true > 0])
    pos_s = np.sort(samples_flat[samples_flat > 0])
    if len(pos_t) < 20 or len(pos_s) < 20:
        return
    n = min(len(pos_t), len(pos_s), 5000)
    qt = pos_t[-n:]
    qs = np.random.choice(pos_s, n, replace=False) if len(pos_s) > n else pos_s
    qs = np.sort(qs)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(qt, qs, s=4, alpha=0.4)
    lim = max(qt.max(), qs.max())
    ax.plot([0, lim], [0, lim], "r--", lw=1)
    ax.set_xlabel("True positive expenditure (quantiles)")
    ax.set_ylabel("Sampled positive expenditure")
    ax.set_title("Tail QQ (positive support)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_quantile_curves(y_true, samples, out: Path) -> None:
    y_true = np.asarray(y_true).reshape(-1)
    levels = np.linspace(0.5, 0.99, 20)
    err_true_vs_sample = []
    for a in levels:
        q_pred = np.quantile(samples, a, axis=1)
        err_true_vs_sample.append(float(np.mean(np.abs(q_pred - y_true))))
    # marginal quantile gap
    marg_err = []
    for a in levels:
        marg_err.append(
            abs(float(np.quantile(samples.reshape(-1), a)) - float(np.quantile(y_true, a)))
        )
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(levels, err_true_vs_sample, "o-", label="per-unit |q̂α(X) − Y|")
    ax.plot(levels, marg_err, "s-", label="marginal |Qα(sample) − Qα(data)|")
    ax.set_xlabel("quantile level α")
    ax.set_ylabel("error")
    ax.set_title("Quantile error curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_k_sweep(metrics_paths: dict[str, Path], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, path in metrics_paths.items():
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        ks, rmses = [], []
        for k, m in sorted(data["by_k"].items(), key=lambda x: int(x[0])):
            ks.append(int(k))
            rmses.append(m["mean_rmse"])
        ax.plot(ks, rmses, "o-", label=name)
    ax.axhline(TWEEDIE_RMSE, color="gray", ls="--", label=f"Tweedie RMSE={TWEEDIE_RMSE:.0f}")
    ax.set_xlabel("K (samples per X)")
    ax.set_ylabel("Mean RMSE")
    ax.set_title("RMSE vs number of samples")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = 50

    # Primary trial for detailed plots
    name0, cfg_p, run_p = TRIALS[0]
    cfg, gate, velocity, cal, x_test, y_test, x_t = load_trial(ROOT / cfg_p, ROOT / run_p, device)
    tail_scale = float(cfg.get("tail_scale", 1.0))
    log_positive = bool(cfg.get("log_positive", True))
    steps = int(cfg.get("sample_steps", 50))

    with torch.no_grad():
        p0_raw = gate_prob_zero(gate, x_t, None).cpu().numpy()
        p0_cal = gate_prob_zero(gate, x_t, cal).cpu().numpy() if cal else p0_raw

    samples_uncal, _ = sample_zifm_multi(
        gate, velocity, x_t, k=K, steps=steps,
        log_positive=log_positive, tail_scale=tail_scale, calibration=None,
    )
    samples_cal, _ = sample_zifm_multi(
        gate, velocity, x_t, k=K, steps=steps,
        log_positive=log_positive, tail_scale=tail_scale, calibration=cal,
    )

    plot_zero_calibration(
        [p0_raw, p0_cal],
        y_test,
        ["uncalibrated gate", "calibrated gate"],
        FIG_DIR / "zero_calibration.png",
    )
    plot_positive_density(
        y_test,
        {"uncalibrated": samples_uncal, "calibrated": samples_cal},
        FIG_DIR / "positive_density.png",
    )
    plot_tail_qq(y_test, samples_cal.reshape(-1), FIG_DIR / "tail_qq_calibrated.png")
    plot_quantile_curves(y_test, samples_cal, FIG_DIR / "quantile_error_curves.png")

    # K sweep for best trial
    plot_k_sweep(
        {
            "uncalibrated": ROOT / run_p / "multisample_large_k.json",
            "calibrated": ROOT / run_p / "multisample_cal_k.json",
        },
        FIG_DIR / "rmse_vs_k.png",
    )

    # Two-trial comparison bar (K=50)
    labels, rmse, posw = [], [], []
    for label, cfg_path, run_dir in TRIALS:
        mpath = ROOT / run_dir / "multisample_cal_k.json"
        if not mpath.exists():
            mpath = ROOT / run_dir / "multisample_metrics.json"
        if not mpath.exists():
            continue
        by_k = json.loads(mpath.read_text())["by_k"]
        m = by_k.get("50", by_k[sorted(by_k.keys(), key=int)[-1]])
        labels.append(label.split("(")[0].strip())
        rmse.append(m["mean_rmse"])
        posw.append(m["positive_wasserstein"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, rmse, color=["#4c72b0", "#dd8452"])
    axes[0].axhline(TWEEDIE_RMSE, color="gray", ls="--")
    axes[0].set_ylabel("Mean RMSE (K=50)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(labels, posw, color=["#4c72b0", "#dd8452"])
    axes[1].set_ylabel("Positive Wasserstein")
    axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle("Rank-1 vs rank-2 sweep trials")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "trial_comparison_bars.png", dpi=150)
    plt.close(fig)

    summary = {
        "figures": [str(p.name) for p in FIG_DIR.glob("*.png")],
        "primary_trial": name0,
        "K_plots": K,
    }
    (FIG_DIR / "plot_manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

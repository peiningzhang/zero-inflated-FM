"""Bucket-level diagnostics for ZI-TabCascade."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import wasserstein_distance

from src.zi_tabcascade.bins import assign_bins, BinSpec
from src.zi_tabcascade.model import ConditionalCascade


def _bucket_pos_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    pos_t = y_true[y_true > 0]
    pos_p = y_pred[y_pred > 0]
    if len(pos_t) < 2 or len(pos_p) < 2:
        return {
            "positive_wasserstein": float("nan"),
            "positive_tail_quantile_error": float("nan"),
        }
    tail_errs = []
    for alpha in (0.9, 0.95, 0.99):
        tail_errs.append(
            abs(float(np.quantile(pos_p, alpha)) - float(np.quantile(pos_t, alpha)))
        )
    return {
        "positive_wasserstein": float(wasserstein_distance(pos_t, pos_p)),
        "positive_tail_quantile_error": float(np.mean(tail_errs)),
    }


def run_bucket_diagnostics(
    model: ConditionalCascade,
    x_test: np.ndarray,
    y_test: np.ndarray,
    k: int = 100,
    steps: int = 50,
    out_dir: Path | None = None,
    fig_dir: Path | None = None,
) -> dict:
    y_test = y_test.reshape(-1)
    spec = model.spec
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=model.device)
    hb = model.encode(xt)

    true_b = assign_bins(y_test, spec)
    pred_b = model.lowres.predict_b(hb).cpu().numpy()
    samples = model.sample(x_test, k=k, steps=steps)

    sampled_b = np.concatenate([assign_bins(samples[i], spec) for i in range(len(x_test))])
    n_cls = spec.n_classes

    def freq(b: np.ndarray) -> dict[str, float]:
        c = np.bincount(b.astype(int), minlength=n_cls).astype(float)
        c /= max(c.sum(), 1)
        return {str(i): float(c[i]) for i in range(n_cls)}

    confusion = np.zeros((n_cls, n_cls), dtype=float)
    for t, p in zip(true_b, pred_b):
        if 0 <= t < n_cls and 0 <= p < n_cls:
            confusion[int(t), int(p)] += 1
    row_sum = confusion.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    confusion_norm = confusion / row_sum

    per_bucket: dict[str, dict] = {}
    for b_id in range(n_cls):
        mask = true_b == b_id
        if mask.sum() == 0:
            continue
        entry = {
            "n_true": int(mask.sum()),
            "freq_true": float(mask.mean()),
            "freq_pred_argmax": float((pred_b == b_id).mean()),
            "freq_sampled": float((sampled_b == b_id).mean()),
        }
        if b_id > 0:
            yt = y_test[mask]
            yp = samples[mask].mean(axis=1)
            entry.update(_bucket_pos_metrics(yt, yp))
            entry["n"] = int(mask.sum())
        per_bucket[str(b_id)] = entry

    report = {
        "stage": model.stage,
        "k": k,
        "true_freq": freq(true_b),
        "pred_argmax_freq": freq(pred_b),
        "sampled_freq": freq(sampled_b),
        "confusion_argmax_norm": confusion_norm.tolist(),
        "per_bucket": per_bucket,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bucket_calibration.json").write_text(json.dumps(report, indent=2))

    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        tag = out_dir.name if out_dir else "diag"
        labels = list(range(n_cls))
        width = 0.25
        x_pos = np.arange(n_cls)
        true_f = [report["true_freq"].get(str(i), 0) for i in labels]
        pred_f = [report["pred_argmax_freq"].get(str(i), 0) for i in labels]
        samp_f = [report["sampled_freq"].get(str(i), 0) for i in labels]
        plt.figure(figsize=(7, 4))
        plt.bar(x_pos - width, true_f, width, label="true")
        plt.bar(x_pos, pred_f, width, label="pred argmax")
        plt.bar(x_pos + width, samp_f, width, label="sampled")
        plt.xlabel("bucket B")
        plt.ylabel("frequency")
        plt.title(f"Bucket freq {tag}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / f"bucket_freq_{tag}.png", dpi=150)
        plt.close()

    return report

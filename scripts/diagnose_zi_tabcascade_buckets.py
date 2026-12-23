#!/usr/bin/env python3
"""Bucket calibration diagnostics for ZI-TabCascade."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_dataset
from src.zi_tabcascade.bins import assign_bins
from src.zi_tabcascade.model import ConditionalCascade, _xy


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def bucket_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    pos_t = y_true[y_true > 0]
    pos_p = y_pred[y_pred > 0]
    if len(pos_t) < 2 or len(pos_p) < 2:
        return {"positive_wasserstein": float("nan"), "positive_tail_quantile_error": float("nan")}
    tail_errs = []
    for alpha in (0.9, 0.95, 0.99):
        tail_errs.append(abs(float(np.quantile(pos_p, alpha)) - float(np.quantile(pos_t, alpha))))
    return {
        "positive_wasserstein": float(wasserstein_distance(pos_t, pos_p)),
        "positive_tail_quantile_error": float(np.mean(tail_errs)),
        "n": int(len(y_true)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--k", type=int, default=50)
    args = parser.parse_args()
    cfg = load_config(args.config)

    dev_name = cfg.get("device", "cuda")
    if dev_name == "cuda" and not torch.cuda.is_available():
        dev_name = "cpu"
    device = torch.device(dev_name)
    run_dir = ROOT / (args.checkpoint or cfg["run_dir"])

    loaded = load_dataset(cfg)
    x_test, y_test = _xy(loaded["splits"]["test"])
    y_test = y_test.reshape(-1)

    model = ConditionalCascade.load(run_dir, device=device, cfg=cfg)
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=device)
    hb = model.encode(xt)

    true_b = assign_bins(y_test, model.spec)
    pred_b = model.lowres.predict_b(hb).cpu().numpy()

    samples = model.sample(x_test, k=args.k, steps=int(cfg.get("sample_steps", 50)))
    sampled_b_list = []
    for i in range(len(x_test)):
        row_y = samples[i]
        row_b = assign_bins(row_y, model.spec)
        sampled_b_list.append(row_b)
    sampled_b = np.concatenate(sampled_b_list)

    n_cls = model.spec.n_classes
    labels = list(range(n_cls))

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
        per_bucket[str(b_id)] = {
            "n_true": int(mask.sum()),
            "freq_true": float(mask.mean()),
            "freq_pred_argmax": float((pred_b == b_id).mean()),
            "freq_sampled": float((sampled_b == b_id).mean()),
        }
        if b_id > 0:
            yt = y_test[mask]
            yp = samples[mask].mean(axis=1)
            per_bucket[str(b_id)].update(bucket_metrics(yt, yp))

    report = {
        "stage": model.stage,
        "run_dir": str(run_dir),
        "k": args.k,
        "true_freq": freq(true_b),
        "pred_argmax_freq": freq(pred_b),
        "sampled_freq": freq(sampled_b),
        "confusion_argmax": confusion.tolist(),
        "confusion_argmax_norm": confusion_norm.tolist(),
        "per_bucket": per_bucket,
    }

    out_json = run_dir / "bucket_calibration.json"
    out_json.write_text(json.dumps(report, indent=2))

    fig_dir = ROOT / "runs/figures/zi_tabcascade"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = run_dir.name

    x_pos = np.arange(n_cls)
    width = 0.25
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

    plt.figure(figsize=(5, 4))
    plt.imshow(confusion_norm, aspect="auto", origin="lower")
    plt.colorbar(label="row-normalized")
    plt.xlabel("pred B")
    plt.ylabel("true B")
    plt.title(f"Bucket confusion {tag}")
    plt.tight_layout()
    plt.savefig(fig_dir / f"bucket_confusion_{tag}.png", dpi=150)
    plt.close()

    print(json.dumps(report, indent=2))
    print(f"Wrote {out_json} and figures to {fig_dir}")


if __name__ == "__main__":
    main()

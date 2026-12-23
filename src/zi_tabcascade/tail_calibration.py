"""Post-hoc tail calibration for ZIFM-gated positive FM samples."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from src.metrics.multi_sample import compute_multisample_metrics


@dataclass
class TailCalibration:
    """Inference-time tail adjustment (velocity trained with training_tail_scale)."""

    method: Literal["none", "inference_scale", "positive_multiplier"] = "inference_scale"
    training_tail_scale: float = 2.0
    inference_tail_scale: float = 2.0
    positive_multiplier: float = 1.0

    def effective_inv_scale(self, module_tail_scale: float) -> float:
        if self.method == "inference_scale":
            return float(self.inference_tail_scale)
        return float(module_tail_scale)

    def apply_positive(self, y: torch.Tensor) -> torch.Tensor:
        if self.method == "positive_multiplier" and self.positive_multiplier != 1.0:
            m = self.positive_multiplier
            return torch.where(y > 0, y * m, y)
        if self.method == "inference_scale" and self.positive_multiplier != 1.0:
            return torch.where(y > 0, y * self.positive_multiplier, y)
        return y

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> TailCalibration:
        return cls(**json.loads(path.read_text()))


def _tail_q_only(metrics: dict[str, float]) -> float:
    return float(metrics.get("positive_tail_quantile_error", float("nan")))


def sweep_inference_tail_scale(
    y_val: np.ndarray,
    sample_fn,
    scales: list[float],
    *,
    k: int = 50,
    max_zero_pooled: float = 0.02,
) -> dict:
    """
    sample_fn(scale) -> (n, k) numpy samples using that inference_tail_scale.
    """
    y_val = y_val.reshape(-1)
    rows = []
    best = None
    for s in scales:
        samples = sample_fn(s)
        m = compute_multisample_metrics(y_val, samples)
        row = {
            "inference_tail_scale": s,
            "positive_tail_quantile_error": _tail_q_only(m),
            "positive_wasserstein": m.get("positive_wasserstein"),
            "zero_mass_error_pooled": m.get("zero_mass_error_pooled"),
            "mean_rmse": m.get("mean_rmse"),
            "feasible": m.get("zero_mass_error_pooled", 1.0) <= max_zero_pooled,
        }
        rows.append(row)
        if not row["feasible"]:
            continue
        if best is None or row["positive_tail_quantile_error"] < best["positive_tail_quantile_error"]:
            best = row

    if best is None:
        best = min(rows, key=lambda r: r["positive_tail_quantile_error"])

    cal = TailCalibration(
        method="inference_scale",
        training_tail_scale=2.0,
        inference_tail_scale=float(best["inference_tail_scale"]),
        positive_multiplier=1.0,
    )
    return {"calibration": cal, "grid": rows, "chosen": best}


def fit_positive_multiplier(
    y_val: np.ndarray,
    samples_base: np.ndarray,
    multipliers: list[float],
    *,
    max_zero_pooled: float = 0.02,
) -> dict:
    """Refine with y_pos *= m after fixed inference scale."""
    rows = []
    best = None
    y_val = y_val.reshape(-1)
    for m in multipliers:
        scaled = np.where(samples_base > 0, samples_base * m, 0.0)
        met = compute_multisample_metrics(y_val, scaled)
        row = {
            "positive_multiplier": m,
            "positive_tail_quantile_error": _tail_q_only(met),
            "positive_wasserstein": met.get("positive_wasserstein"),
            "zero_mass_error_pooled": met.get("zero_mass_error_pooled"),
            "feasible": met.get("zero_mass_error_pooled", 1.0) <= max_zero_pooled,
        }
        rows.append(row)
        if not row["feasible"]:
            continue
        if best is None or row["positive_tail_quantile_error"] < best["positive_tail_quantile_error"]:
            best = row
    if best is None:
        best = min(rows, key=lambda r: r["positive_tail_quantile_error"])
    return {"grid": rows, "chosen": best}

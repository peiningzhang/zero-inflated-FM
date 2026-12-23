"""Post-hoc calibration for the zero gate P(Y=0|X)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression


@dataclass
class GateCalibration:
    method: Literal["none", "temperature", "isotonic"]
    temperature: float = 1.0
    isotonic_x: list[float] | None = None
    isotonic_y: list[float] | None = None

    def apply_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.method == "none":
            return logits
        if self.method == "temperature":
            return logits / self.temperature
        raise ValueError(f"apply_logits not for method {self.method}")

    def prob_zero(self, logits: torch.Tensor) -> torch.Tensor:
        if self.method == "isotonic":
            p = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            cal = self._isotonic_predict(p)
            return torch.from_numpy(cal).to(logits.device, dtype=logits.dtype).view_as(logits)
        return torch.sigmoid(self.apply_logits(logits))

    def _isotonic_predict(self, p: np.ndarray) -> np.ndarray:
        assert self.isotonic_x is not None and self.isotonic_y is not None
        xp = np.array(self.isotonic_x)
        yp = np.array(self.isotonic_y)
        return np.interp(p, xp, yp, left=yp[0], right=yp[-1])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> GateCalibration:
        data = json.loads(path.read_text())
        return cls(**data)


def fit_temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
    max_iter: int = 100,
) -> float:
    """Find T minimizing BCE on validation logits."""
    log_t = torch.nn.Parameter(torch.zeros(1))
    x = torch.from_numpy(logits.astype(np.float32))
    y = torch.from_numpy(labels.astype(np.float32))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        t = log_t.exp().clamp(min=1e-3)
        loss = F.binary_cross_entropy_with_logits(x / t, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(min=1e-3).item())


def fit_isotonic(
    logits: np.ndarray,
    labels: np.ndarray,
) -> GateCalibration:
    p = 1.0 / (1.0 + np.exp(-logits))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p, labels)
    # Store breakpoints for JSON serialization
    xs = iso.X_thresholds_.tolist()
    ys = iso.y_thresholds_.tolist()
    return GateCalibration(method="isotonic", isotonic_x=xs, isotonic_y=ys)


def fit_gate_calibrators(
    logits: np.ndarray,
    labels: np.ndarray,
) -> dict[str, GateCalibration]:
    """Fit temperature and isotonic; pick lower Brier on val."""
    t = fit_temperature_scaling(logits, labels)
    temp_cal = GateCalibration(method="temperature", temperature=t)

    iso_cal = fit_isotonic(logits, labels)
    none_cal = GateCalibration(method="none")

    def brier(cal: GateCalibration) -> float:
        lg = torch.from_numpy(logits.astype(np.float32))
        p = cal.prob_zero(lg).numpy()
        return float(np.mean((p - labels) ** 2))

    candidates = {"none": none_cal, "temperature": temp_cal, "isotonic": iso_cal}
    scores = {k: brier(v) for k, v in candidates.items()}
    best = min(scores, key=scores.get)
    return {"chosen": candidates[best], "all": candidates, "brier": scores}

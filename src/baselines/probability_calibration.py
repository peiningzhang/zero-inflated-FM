"""Validation-set calibration for baseline zero-gate probabilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.zifm.gate_calibration import (
    GateCalibration,
    fit_gate_calibrators,
    fit_isotonic,
    fit_temperature_scaling,
)


def logits_from_p0(p0: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p0, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def p0_from_logits(logits: np.ndarray) -> np.ndarray:
    lg = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-lg))


def brier_score(p0: np.ndarray, y_zero: np.ndarray) -> float:
    y = np.asarray(y_zero, dtype=np.float64).reshape(-1)
    p = np.asarray(p0, dtype=np.float64).reshape(-1)
    return float(np.mean((p - y) ** 2))


def fit_prevalence_bias(logits: np.ndarray, labels: np.ndarray) -> float:
    """Scalar intercept b s.t. mean(sigmoid(logit + b)) ~= mean(labels) on val."""
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    target = float(np.mean(labels))
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(p0_from_logits(lg + mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Platt scaling: p = sigmoid(a * logit + b). Returns (a, b)."""
    x = np.asarray(logits, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    clf = LogisticRegression(C=1e10, max_iter=500, solver="lbfgs")
    clf.fit(x, y)
    a = float(clf.coef_.reshape(-1)[0])
    b = float(clf.intercept_.reshape(-1)[0])
    return a, b


@dataclass
class BaselineCalibrator:
    method: Literal["none", "temperature", "isotonic", "platt", "prevalence"]
    temperature: float = 1.0
    isotonic_x: list[float] | None = None
    isotonic_y: list[float] | None = None
    platt_a: float = 1.0
    platt_b: float = 0.0
    prevalence_bias: float = 0.0

    def prob_zero(self, logits: np.ndarray) -> np.ndarray:
        lg = np.asarray(logits, dtype=np.float64).reshape(-1)
        if self.method == "none":
            return p0_from_logits(lg)
        if self.method == "temperature":
            return p0_from_logits(lg / self.temperature)
        if self.method == "prevalence":
            return p0_from_logits(lg + self.prevalence_bias)
        if self.method == "platt":
            return p0_from_logits(self.platt_a * lg + self.platt_b)
        if self.method == "isotonic":
            p = p0_from_logits(lg)
            xp = np.array(self.isotonic_x)
            yp = np.array(self.isotonic_y)
            return np.interp(p, xp, yp, left=yp[0], right=yp[-1])
        raise ValueError(f"Unknown method {self.method}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> BaselineCalibrator:
        return cls(**json.loads(path.read_text()))


def _gate_to_baseline(g: GateCalibration) -> BaselineCalibrator:
    return BaselineCalibrator(
        method=g.method,
        temperature=g.temperature,
        isotonic_x=g.isotonic_x,
        isotonic_y=g.isotonic_y,
    )


def fit_all_baseline_calibrators(
    logits: np.ndarray,
    labels: np.ndarray,
) -> tuple[BaselineCalibrator, dict[str, float], str]:
    """
    Fit temperature, isotonic, platt, prevalence; pick lowest val Brier.
    Returns (chosen, brier_scores, method_name).
    """
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)

    gate_result = fit_gate_calibrators(lg, y)
    candidates: dict[str, BaselineCalibrator] = {
        "none": BaselineCalibrator(method="none"),
        "temperature": _gate_to_baseline(gate_result["all"]["temperature"]),
        "isotonic": _gate_to_baseline(gate_result["all"]["isotonic"]),
    }
    a, b = fit_platt(lg, y)
    candidates["platt"] = BaselineCalibrator(method="platt", platt_a=a, platt_b=b)
    pb = fit_prevalence_bias(lg, y)
    candidates["prevalence"] = BaselineCalibrator(method="prevalence", prevalence_bias=pb)

    scores = {name: brier_score(cal.prob_zero(lg), y) for name, cal in candidates.items()}
    best = min(scores, key=scores.get)
    return candidates[best], scores, best

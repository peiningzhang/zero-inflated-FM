"""Bin assignment for ZI-TabCascade stages 1a, 1b, 2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

StageName = Literal["1a", "1b", "2"]


@dataclass
class BinSpec:
    stage: str
    n_positive_bins: int
    # edges[i] <= log1p(y) < edges[i+1] -> bin i+1 (1-indexed positive bins)
    log_edges: list[float]
    discretization: str = "quantile"

    @property
    def n_classes(self) -> int:
        if self.stage == "1a":
            return self.n_positive_bins
        return self.n_positive_bins + 1  # includes B=0

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> BinSpec:
        return cls(**json.loads(path.read_text()))


def fit_bin_spec(
    y_train: np.ndarray,
    stage: StageName,
    n_positive_bins: int = 4,
    discretization: str = "quantile",
) -> BinSpec:
    y = y_train.reshape(-1)
    pos = y[y > 0]
    if len(pos) < n_positive_bins + 1:
        raise ValueError(f"Not enough positive samples for {n_positive_bins} bins")
    logy = np.log1p(pos)
    if discretization == "quantile":
        qs = np.linspace(0, 1, n_positive_bins + 1)[1:-1]
        edges = np.quantile(logy, qs).tolist()
    else:
        edges = np.linspace(logy.min(), logy.max(), n_positive_bins + 1)[1:-1].tolist()
    edges = sorted(set(float(e) for e in edges))
    while len(edges) < n_positive_bins - 1:
        edges.append(edges[-1] + 1e-3 if edges else 0.0)
    return BinSpec(
        stage=stage,
        n_positive_bins=n_positive_bins,
        log_edges=edges[: n_positive_bins - 1],
        discretization=discretization,
    )


def _assign_positive_log_bins(logy: np.ndarray, spec: BinSpec) -> np.ndarray:
    """Map log1p(y) to bins 1..K (1-indexed)."""
    edges = [-np.inf] + spec.log_edges + [np.inf]
    out = np.zeros(len(logy), dtype=np.int64)
    for i in range(spec.n_positive_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (logy >= lo) & (logy < hi)
        out[mask] = i + 1
    return out


def assign_bins(y: np.ndarray, spec: BinSpec) -> np.ndarray:
    y = y.reshape(-1).astype(np.float64)
    n = len(y)
    b = np.zeros(n, dtype=np.int64)

    if spec.stage == "1a":
        pos = y > 0
        if pos.any():
            b[pos] = _assign_positive_log_bins(np.log1p(y[pos]), spec)
        return b

    if spec.stage in ("1b", "2"):
        zero = y <= 0
        b[zero] = 0
        pos = y > 0
        if pos.any():
            b[pos] = _assign_positive_log_bins(np.log1p(y[pos]), spec)
        return b

    raise ValueError(f"Unknown stage {spec.stage}")

"""Low-resolution head p(B | X) as MLP categorical classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mlp import MLP


class LowResMLP(nn.Module):
    def __init__(self, h_dim: int, n_classes: int, hidden: int = 128, label_smoothing: float = 0.0):
        super().__init__()
        self.n_classes = n_classes
        self.label_smoothing = label_smoothing
        self.mlp = MLP(h_dim, hidden, n_classes, layers=3)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h)

    def loss(
        self,
        h: torch.Tensor,
        b: torch.Tensor,
        class_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward(h)
        return F.cross_entropy(
            logits,
            b.long(),
            weight=class_weights,
            label_smoothing=self.label_smoothing,
        )

    def predict_b(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward(h).argmax(dim=-1)

    @torch.no_grad()
    def sample_b(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.forward(h)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


class ZeroAuxHead(nn.Module):
    """Auxiliary P(Y=0|X) for Stage 1a when low-res has no zero class."""

    def __init__(self, h_dim: int, hidden: int = 64):
        super().__init__()
        self.mlp = MLP(h_dim, hidden, 1, layers=2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h).squeeze(-1)

    def loss(self, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        target = (y.squeeze(-1) <= 0).float()
        return F.binary_cross_entropy_with_logits(self.forward(h), target)

    @torch.no_grad()
    def prob_zero(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(h))


def bucket_freq_calibration_loss(
    logits: torch.Tensor,
    target_freq: torch.Tensor,
) -> torch.Tensor:
    """Match batch-marginal bucket probs to train frequencies."""
    pred = torch.softmax(logits, dim=-1).mean(dim=0)
    target = target_freq / target_freq.sum().clamp(min=1e-8)
    return F.l1_loss(pred, target)

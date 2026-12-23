"""Shared condition encoders for ZI-TabCascade."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.mlp import MLP


class IdentityEncoder(nn.Module):
    """Legacy passthrough: h = X."""

    def __init__(self, x_dim: int):
        super().__init__()
        self.out_dim = x_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


class MLPEncoder(nn.Module):
    """Shared tabular encoder with residual blocks."""

    def __init__(self, x_dim: int, hidden: int, h_dim: int | None = None, layers: int = 3):
        super().__init__()
        h_dim = h_dim or hidden
        self.proj = nn.Linear(x_dim, h_dim)
        self.act = nn.SiLU()
        self.blocks = nn.Sequential(*[ResidualBlock(h_dim) for _ in range(max(layers - 1, 0))])
        self.out_dim = h_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.proj(x))
        return self.blocks(h)


def build_encoder(name: str, x_dim: int, hidden: int, h_dim: int | None = None) -> nn.Module:
    if name in ("none", "identity", ""):
        return IdentityEncoder(x_dim)
    if name == "mlp":
        return MLPEncoder(x_dim, hidden, h_dim=h_dim or hidden)
    raise ValueError(f"Unknown encoder: {name}")

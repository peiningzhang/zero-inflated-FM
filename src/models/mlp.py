"""Small MLP building blocks."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, layers: int = 3):
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        mods: list[nn.Module] = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.SiLU())
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ZeroGateMLP(nn.Module):
    """Predicts P(Y=0 | X)."""

    def __init__(self, x_dim: int, hidden: int = 128, layers: int = 3):
        super().__init__()
        self.mlp = MLP(x_dim, hidden, 1, layers=layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)

    def prob_zero(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


class VelocityMLP(nn.Module):
    """Conditional velocity v(t, y, x) for flow matching."""

    def __init__(self, x_dim: int, hidden: int = 128, layers: int = 4):
        super().__init__()
        self.mlp = MLP(x_dim + 2, hidden, 1, layers=layers)

    def forward(self, t: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.expand(y.shape[0])
        t = t.view(-1, 1).to(dtype=y.dtype, device=y.device)
        inp = torch.cat([x, y, t], dim=-1)
        return self.mlp(inp)

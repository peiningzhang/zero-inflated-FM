"""ZIFM model variants: baseline, shared encoder, deep MLP, dual velocity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.mlp import MLP, VelocityMLP, ZeroGateMLP
from src.zi_tabcascade.encoders import MLPEncoder
from src.zifm.positive_transform import LogPositiveTransform


class EncZIFMCore(nn.Module):
    """Shared residual encoder + separate gate / velocity heads."""

    def __init__(
        self,
        x_dim: int,
        hidden: int = 256,
        h_dim: int = 256,
        encoder_layers: int = 3,
        gate_layers: int = 3,
        velocity_layers: int = 4,
        velocity_hidden: int | None = None,
    ):
        super().__init__()
        vhidden = velocity_hidden or hidden
        self.encoder = MLPEncoder(x_dim, hidden, h_dim=h_dim, layers=encoder_layers)
        h = self.encoder.out_dim
        self.gate_head = MLP(h, hidden, 1, layers=gate_layers)
        self.velocity_head = MLP(h + 2, vhidden, 1, layers=velocity_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def gate_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate_head(self.encode(x)).squeeze(-1)

    def velocity(self, t: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.expand(y.shape[0])
        t = t.view(-1, 1).to(dtype=y.dtype, device=y.device)
        h = self.encode(x)
        return self.velocity_head(torch.cat([h, y, t], dim=-1))


class EncGateAdapter(nn.Module):
    def __init__(self, core: EncZIFMCore):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core.gate_logits(x)


class EncVelocityAdapter(nn.Module):
    def __init__(self, core: EncZIFMCore):
        super().__init__()
        self.core = core

    def forward(self, t: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.core.velocity(t, y, x)


class DualVelocityMLP(nn.Module):
    """Body + tail velocity heads; training routes by positive y quantile."""

    def __init__(
        self,
        x_dim: int,
        hidden: int = 256,
        body_layers: int = 4,
        tail_layers: int = 4,
        tail_quantile: float = 0.9,
    ):
        super().__init__()
        self.tail_quantile = float(tail_quantile)
        self.body = VelocityMLP(x_dim, hidden, layers=body_layers)
        self.tail = VelocityMLP(x_dim, hidden, layers=tail_layers)
        self.register_buffer("log_threshold", torch.tensor(0.0))

    def set_threshold_from_y(self, y: torch.Tensor) -> None:
        yv = y.reshape(-1)
        pos = yv[yv > 0]
        if len(pos) == 0:
            return
        q = torch.quantile(torch.log1p(pos), self.tail_quantile)
        self.log_threshold.copy_(q)

    def _is_tail(self, y: torch.Tensor) -> torch.Tensor:
        yv = y.squeeze(-1)
        return (yv > 0) & (torch.log1p(yv.clamp(min=0)) >= self.log_threshold)

    def forward(self, t: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return self.body(t, y, x)

        tail_mask = self._is_tail(y)
        out = torch.zeros(y.shape[0], 1, device=y.device, dtype=y.dtype)
        if (~tail_mask).any():
            idx = ~tail_mask
            t_sub = t[idx] if t.numel() == y.shape[0] else t
            out[idx] = self.body(t_sub, y[idx], x[idx])
        if tail_mask.any():
            idx = tail_mask
            t_sub = t[idx] if t.numel() == y.shape[0] else t
            out[idx] = self.tail(t_sub, y[idx], x[idx])
        return out


def build_zifm_models(cfg: dict, x_dim: int) -> tuple[nn.Module, nn.Module]:
    arch = str(cfg.get("zifm_arch", "baseline"))
    hidden = int(cfg.get("hidden", 256))
    gate_layers = int(cfg.get("gate_layers", 3))
    velocity_layers = int(cfg.get("velocity_layers", 4))
    velocity_hidden = int(cfg.get("velocity_hidden", hidden))

    if arch == "baseline":
        gate = ZeroGateMLP(x_dim, hidden, layers=gate_layers)
        velocity = VelocityMLP(x_dim, velocity_hidden, layers=velocity_layers)
        return gate, velocity

    if arch == "enc":
        core = EncZIFMCore(
            x_dim,
            hidden=hidden,
            h_dim=int(cfg.get("h_dim", hidden)),
            encoder_layers=int(cfg.get("encoder_layers", 3)),
            gate_layers=gate_layers,
            velocity_layers=velocity_layers,
            velocity_hidden=velocity_hidden,
        )
        return EncGateAdapter(core), EncVelocityAdapter(core)

    if arch == "deep":
        gate = ZeroGateMLP(x_dim, hidden, layers=gate_layers)
        velocity = VelocityMLP(x_dim, velocity_hidden, layers=velocity_layers)
        return gate, velocity

    if arch == "dual":
        velocity = DualVelocityMLP(
            x_dim,
            hidden=hidden,
            body_layers=velocity_layers,
            tail_layers=int(cfg.get("tail_velocity_layers", velocity_layers)),
            tail_quantile=float(cfg.get("tail_quantile", 0.9)),
        )
        gate = ZeroGateMLP(x_dim, hidden, layers=gate_layers)
        return gate, velocity

    raise ValueError(f"Unknown zifm_arch: {arch}")


def zifm_trainable_parameters(
    gate: nn.Module,
    velocity: nn.Module,
    arch: str,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Parameter lists for separate gate / velocity Adam optimizers."""
    if arch == "enc" and isinstance(gate, EncGateAdapter):
        core = gate.core
        # Encoder only in velocity group so gate/velocity backward can run back-to-back
        # without stepping shared weights between passes.
        gate_params = list(core.gate_head.parameters())
        vel_params = list(core.encoder.parameters()) + list(core.velocity_head.parameters())
        return gate_params, vel_params
    return list(gate.parameters()), list(velocity.parameters())


def save_zifm_checkpoint(
    path: Path,
    gate: nn.Module,
    velocity: nn.Module,
    cfg: dict,
    x_dim: int,
    log_transform: LogPositiveTransform | None = None,
) -> None:
    arch = str(cfg.get("zifm_arch", "baseline"))
    payload: dict[str, Any] = {
        "x_dim": x_dim,
        "zifm_arch": arch,
        "hidden": int(cfg.get("hidden", 256)),
        "gate_layers": int(cfg.get("gate_layers", 3)),
        "velocity_layers": int(cfg.get("velocity_layers", 4)),
        "velocity_hidden": int(cfg.get("velocity_hidden", cfg.get("hidden", 256))),
        "h_dim": int(cfg.get("h_dim", cfg.get("hidden", 256))),
        "encoder_layers": int(cfg.get("encoder_layers", 3)),
        "tail_quantile": float(cfg.get("tail_quantile", 0.9)),
    }
    if log_transform is not None:
        payload["log_transform"] = log_transform.to_dict()
    if arch == "enc" and isinstance(gate, EncGateAdapter):
        payload["model"] = gate.core.state_dict()
    else:
        payload["gate"] = gate.state_dict()
        payload["velocity"] = velocity.state_dict()
    torch.save(payload, path)


def load_zifm_from_checkpoint(
    ckpt_path: Path,
    cfg: dict | None,
    device: torch.device,
) -> tuple[nn.Module, nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta = {k: ckpt[k] for k in ckpt if k not in ("gate", "velocity", "model")}
    x_dim = int(ckpt["x_dim"])
    merged = dict(cfg or {})
    merged.setdefault("zifm_arch", ckpt.get("zifm_arch", "baseline"))
    for key in ("hidden", "gate_layers", "velocity_layers", "velocity_hidden", "h_dim", "encoder_layers", "tail_quantile"):
        if key in ckpt:
            merged[key] = ckpt[key]

    gate, velocity = build_zifm_models(merged, x_dim)
    arch = str(merged.get("zifm_arch", "baseline"))

    if arch == "enc" and "model" in ckpt:
        assert isinstance(gate, EncGateAdapter)
        gate.core.load_state_dict(ckpt["model"])
    else:
        gate.load_state_dict(ckpt["gate"])
        velocity.load_state_dict(ckpt["velocity"])

    gate.to(device)
    velocity.to(device)
    return gate, velocity, meta


def maybe_update_dual_threshold(velocity: nn.Module, loader) -> None:
    if not isinstance(velocity, DualVelocityMLP):
        return
    ys = []
    for _, yb in loader:
        ys.append(yb)
    if ys:
        velocity.set_threshold_from_y(torch.cat(ys, dim=0))

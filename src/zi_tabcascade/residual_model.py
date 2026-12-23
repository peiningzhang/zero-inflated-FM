"""Residual ZI-TabCascade: learn delta over frozen ZIFM positive base."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.zi_tabcascade.bins import BinSpec, assign_bins, fit_bin_spec
from src.zi_tabcascade.condition_encoder import to_tensor
from src.zi_tabcascade.encoders import build_encoder
from src.zi_tabcascade.highres_cfm import DeltaHighResCFM
from src.zi_tabcascade.lowres_mlp import LowResMLP, bucket_freq_calibration_loss
from src.zifm.frozen_sampler import FrozenZIFMSampler


def _xy(split) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(split, dict):
        return split["x"], split["y"]
    return split[0], split[1]


class ResidualCascade(torch.nn.Module):
    """Trainable residual cascade on top of frozen ZIFM samples."""

    def __init__(
        self,
        x_dim: int,
        spec: BinSpec,
        frozen_sampler: FrozenZIFMSampler,
        hidden: int = 128,
        h_dim: int | None = None,
        encoder_name: str = "mlp",
        device: torch.device | None = None,
        delta_max: float = 2.0,
        z_base_proj_dim: int = 16,
        lowres_label_smoothing: float = 0.0,
        lambda_bucket_cal: float = 0.0,
    ):
        super().__init__()
        self.x_dim = x_dim
        self.spec = spec
        self.stage = spec.stage
        self.device = device or torch.device("cpu")
        self.lambda_bucket_cal = float(lambda_bucket_cal)
        self.frozen = frozen_sampler

        self.encoder = build_encoder(encoder_name, x_dim, hidden, h_dim=h_dim)
        h_dim_eff = self.encoder.out_dim
        self.lowres = LowResMLP(
            h_dim_eff,
            spec.n_classes,
            hidden=hidden,
            label_smoothing=lowres_label_smoothing,
        )
        self.delta_cfm = DeltaHighResCFM(
            h_dim_eff,
            n_bins=spec.n_positive_bins,
            hidden=hidden,
            z_base_dim=z_base_proj_dim,
            delta_max=delta_max,
        )
        self.to(self.device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def train_epoch(
        self,
        loader: DataLoader,
        opt: torch.optim.Optimizer,
        *,
        lambda_low: float = 1.0,
        lambda_high: float = 1.0,
    ) -> dict[str, float]:
        self.train()
        totals = {"loss": 0.0, "low": 0.0, "delta": 0.0, "bucket_cal": 0.0}
        n_batches = 0
        for xb, yb in loader:
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            hb = self.encode(xb)

            b_np = assign_bins(yb.cpu().numpy(), self.spec)
            b = torch.as_tensor(b_np, device=self.device, dtype=torch.long)

            with torch.no_grad():
                y_base = self.frozen.sample_positive_base(xb, n_draws=1).squeeze(1).unsqueeze(-1)

            opt.zero_grad()
            loss_low = self.lowres.loss(hb, b)
            pos = b > 0
            if pos.any():
                loss_delta = self.delta_cfm.loss(hb[pos], b[pos], yb[pos], y_base[pos])
            else:
                loss_delta = torch.tensor(0.0, device=self.device, requires_grad=True)

            loss_bucket = torch.tensor(0.0, device=self.device)
            if self.lambda_bucket_cal > 0:
                loss_bucket = bucket_freq_calibration_loss(
                    self.lowres.forward(hb),
                    torch.as_tensor(np.bincount(b_np, minlength=self.spec.n_classes), device=self.device, dtype=torch.float32),
                )
            loss = lambda_low * loss_low + lambda_high * loss_delta + self.lambda_bucket_cal * loss_bucket
            loss.backward()
            opt.step()

            totals["loss"] += loss.item()
            totals["low"] += loss_low.item()
            totals["delta"] += loss_delta.item()
            totals["bucket_cal"] += loss_bucket.item()
            n_batches += 1
        return {k: v / max(n_batches, 1) for k, v in totals.items()}

    @torch.no_grad()
    def sample(self, x: np.ndarray, k: int = 100, steps: int = 50, batch_size: int = 512) -> np.ndarray:
        self.eval()
        xt = to_tensor(x, self.device)
        out = []
        for s in range(0, xt.shape[0], batch_size):
            e = min(s + batch_size, xt.shape[0])
            xb = xt[s:e]
            hb = self.encode(xb)
            nb = xb.shape[0]
            x_rep = xb.repeat_interleave(k, dim=0)
            h_rep = hb.repeat_interleave(k, dim=0)
            b_rep = self.lowres.sample_b(h_rep)
            y_base_rep = self.frozen.sample_positive_base(x_rep, n_draws=1, steps=steps).squeeze(1)
            delta = self.delta_cfm.sample_delta(h_rep, b_rep, y_base_rep.unsqueeze(-1), steps=steps)
            z_out = torch.log1p(y_base_rep.clamp(min=0)) + delta.squeeze(-1)
            y_pos = torch.expm1(z_out).clamp(min=0)
            y_pos = torch.where(b_rep == 0, torch.zeros_like(y_pos), y_pos)

            p0 = self.frozen.prob_zero(xb).unsqueeze(1).expand(-1, k).reshape(-1)
            is_zero = torch.rand_like(p0) < p0
            y = torch.where(is_zero, torch.zeros_like(y_pos), y_pos)
            out.append(y.view(nb, k).cpu().numpy())
        return np.concatenate(out, axis=0)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.spec.save(out_dir / "bin_edges.json")
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "lowres": self.lowres.state_dict(),
                "delta_cfm": self.delta_cfm.state_dict(),
                "x_dim": self.x_dim,
                "h_dim": self.encoder.out_dim,
                "stage": self.stage,
            },
            out_dir / "checkpoint.pt",
        )
        (out_dir / "config.json").write_text(json.dumps({"stage": self.stage}, indent=2))

    @classmethod
    def load(
        cls,
        out_dir: Path,
        frozen_sampler: FrozenZIFMSampler,
        cfg: dict,
        device: torch.device | None = None,
    ) -> "ResidualCascade":
        spec = BinSpec.load(out_dir / "bin_edges.json")
        ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        hidden = int(cfg.get("hidden", 128))
        model = cls(
            x_dim=int(ckpt["x_dim"]),
            spec=spec,
            frozen_sampler=frozen_sampler,
            hidden=hidden,
            h_dim=int(ckpt.get("h_dim", hidden)),
            encoder_name=str(cfg.get("encoder", "mlp")),
            device=device or torch.device("cpu"),
            delta_max=float(cfg.get("delta_max", 2.0)),
            z_base_proj_dim=int(cfg.get("z_base_proj_dim", 16)),
            lambda_bucket_cal=float(cfg.get("lambda_bucket_cal", 0.0)),
        )
        model.encoder.load_state_dict(ckpt["encoder"])
        model.lowres.load_state_dict(ckpt["lowres"])
        model.delta_cfm.load_state_dict(ckpt["delta_cfm"])
        return model


def build_residual_from_splits(
    splits: dict[str, Any],
    cfg: dict,
    frozen_sampler: FrozenZIFMSampler,
    device: torch.device | None = None,
) -> ResidualCascade:
    x_train, y_train = _xy(splits["train"])
    stage = str(cfg.get("stage", "2"))
    n_bins = int(cfg.get("n_positive_bins", 4))
    spec = fit_bin_spec(y_train, stage=stage, n_positive_bins=n_bins)
    return ResidualCascade(
        x_dim=x_train.shape[1],
        spec=spec,
        frozen_sampler=frozen_sampler,
        hidden=int(cfg.get("hidden", 128)),
        h_dim=int(cfg.get("h_dim", cfg.get("hidden", 128))),
        encoder_name=str(cfg.get("encoder", "mlp")),
        device=device,
        delta_max=float(cfg.get("delta_max", 2.0)),
        z_base_proj_dim=int(cfg.get("z_base_proj_dim", 16)),
        lowres_label_smoothing=float(cfg.get("label_smoothing", 0.0)),
        lambda_bucket_cal=float(cfg.get("lambda_bucket_cal", 0.0)),
    )


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32).unsqueeze(-1),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

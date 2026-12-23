"""Conditional cascade p(Y|X) ≈ p(B|X) p(Z|X,B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.zi_tabcascade.bins import BinSpec, assign_bins, fit_bin_spec
from src.zi_tabcascade.condition_encoder import to_tensor
from src.zi_tabcascade.encoders import build_encoder
from src.zi_tabcascade.highres_cfm import HighResCFM, TailConfig, sample_y_multi
from src.zi_tabcascade.lowres_mlp import LowResMLP, ZeroAuxHead, bucket_freq_calibration_loss
from src.zi_tabcascade.mean_cal import ConditionalMeanHead
from src.zi_tabcascade.zifm_positive_fm import ZifmPositiveFM, sample_y_multi_zifm_fm


class ConditionalCascade(nn.Module):
    def __init__(
        self,
        x_dim: int,
        spec: BinSpec,
        hidden: int = 128,
        h_dim: int | None = None,
        encoder_name: str = "identity",
        device: torch.device | None = None,
        label_smoothing: float = 0.0,
        tail_config: TailConfig | None = None,
        lowres_class_weights: torch.Tensor | None = None,
        tail_replay_frac: float = 0.0,
        tail_replay_indices: np.ndarray | None = None,
        bucket_train_freq: torch.Tensor | None = None,
        dual_tail_head: bool = False,
        tail_bin: int = 4,
        hybrid_mean: bool = False,
        highres_backend: str = "cfm",
        zifm_hidden: int = 256,
        log_positive: bool = True,
        zifm_condition_mode: str = "x_only",
    ):
        super().__init__()
        self.x_dim = x_dim
        self.spec = spec
        self.stage = spec.stage
        self.device = device or torch.device("cpu")
        self.encoder_name = encoder_name
        self.lowres_class_weights = lowres_class_weights
        self.tail_replay_frac = tail_replay_frac
        self.tail_replay_indices = tail_replay_indices
        self.dual_tail_head = dual_tail_head
        self.tail_bin = tail_bin
        self.hybrid_mean = hybrid_mean
        self.highres_backend = highres_backend
        self._tail_config = tail_config

        self.encoder = build_encoder(encoder_name, x_dim, hidden, h_dim=h_dim)
        h_dim_eff = self.encoder.out_dim

        n_low = spec.n_classes
        n_emb_bins = spec.n_positive_bins
        self.lowres = LowResMLP(h_dim_eff, n_low, hidden=hidden, label_smoothing=label_smoothing)
        self.zero_aux = ZeroAuxHead(h_dim_eff, hidden=hidden // 2) if spec.stage == "1a" else None
        if highres_backend == "zifm":
            tail_scale = float(tail_config.tail_scale if tail_config else 2.0)
            self.highres = ZifmPositiveFM(
                x_dim,
                hidden=zifm_hidden,
                log_positive=log_positive,
                tail_scale=tail_scale,
                condition_mode=zifm_condition_mode,  # type: ignore[arg-type]
                n_bins=n_emb_bins if zifm_condition_mode == "x_plus_bucket" else 0,
            )
        else:
            self.highres = HighResCFM(
                h_dim_eff,
                n_emb_bins,
                hidden=hidden,
                dual_tail_head=dual_tail_head,
                tail_bin=tail_bin,
            )
            if tail_config is not None:
                self.highres.set_tail_config(tail_config)
        self.mean_head = (
            ConditionalMeanHead(h_dim_eff, hidden=max(hidden // 2, 64))
            if hybrid_mean
            else None
        )
        if bucket_train_freq is not None:
            self.register_buffer("bucket_train_freq", bucket_train_freq)
        else:
            self.bucket_train_freq = None
        self.velocity_only = False
        self.to(self.device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def _highres_loss(
        self,
        x_pos: torch.Tensor,
        h_pos: torch.Tensor,
        b_pos: torch.Tensor,
        y_pos: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(self.highres, ZifmPositiveFM):
            return self.highres.loss(x_pos, y_pos, b_pos if self.highres.bin_emb else None)
        return self.highres.loss(h_pos, b_pos, y_pos)

    def train_epoch(
        self,
        loader: DataLoader,
        opt: torch.optim.Optimizer,
        lambda_low: float = 1.0,
        lambda_high: float = 1.0,
        lambda_zero: float = 1.0,
        lambda_bucket_cal: float = 0.0,
        lambda_mean: float = 0.0,
    ) -> dict[str, float]:
        self.train()
        totals = {"loss": 0.0, "low": 0.0, "high": 0.0, "zero": 0.0, "bucket_cal": 0.0, "mean": 0.0}
        n_batches = 0
        replay = self.tail_replay_indices
        replay_frac = self.tail_replay_frac

        for xb, yb in loader:
            xb = xb.to(self.device)
            yb = yb.to(self.device)

            if self.velocity_only:
                opt.zero_grad()
                pos = yb.squeeze(-1) > 0
                loss_high = torch.tensor(0.0, device=self.device)
                if pos.any():
                    if isinstance(self.highres, ZifmPositiveFM):
                        loss_high = self.highres.loss(xb[pos], yb[pos], None)
                    else:
                        b_np = assign_bins(yb[pos].cpu().numpy(), self.spec)
                        b_pos = torch.as_tensor(b_np, device=self.device, dtype=torch.long)
                        loss_high = self._highres_loss(
                            xb[pos], self.encode(xb[pos]), b_pos, yb[pos]
                        )
                loss = lambda_high * loss_high
                loss.backward()
                opt.step()
                totals["loss"] += loss.item()
                totals["high"] += loss_high.item()
                n_batches += 1
                continue

            if replay is not None and replay_frac > 0 and len(replay) > 0:
                n_rep = max(1, int(replay_frac * xb.shape[0]))
                pick = np.random.choice(replay, size=n_rep, replace=True)
                x_rep = loader.dataset.tensors[0][pick].to(self.device)
                y_rep = loader.dataset.tensors[1][pick].to(self.device)
                if y_rep.dim() == 1:
                    y_rep = y_rep.unsqueeze(-1)
                xb[-n_rep:] = x_rep
                yb[-n_rep:] = y_rep

            hb = self.encode(xb)
            b_np = assign_bins(yb.cpu().numpy(), self.spec)
            b = torch.as_tensor(b_np, device=self.device, dtype=torch.long)

            opt.zero_grad()
            loss_low = torch.tensor(0.0, device=self.device)
            loss_high = torch.tensor(0.0, device=self.device)
            loss_zero = torch.tensor(0.0, device=self.device)
            loss_bucket_cal = torch.tensor(0.0, device=self.device)
            loss_mean = torch.tensor(0.0, device=self.device)
            cw = self.lowres_class_weights
            if cw is not None:
                cw = cw.to(self.device)

            if self.stage == "1a":
                if self.zero_aux is not None:
                    loss_zero = self.zero_aux.loss(hb, yb)
                pos = yb.squeeze(-1) > 0
                if pos.any():
                    loss_low = self.lowres.loss(hb[pos], b[pos] - 1, class_weights=cw)
                    loss_high = self._highres_loss(xb[pos], hb[pos], b[pos], yb[pos])
            else:
                loss_low = self.lowres.loss(hb, b, class_weights=cw)
                if lambda_bucket_cal > 0 and self.bucket_train_freq is not None:
                    loss_bucket_cal = bucket_freq_calibration_loss(
                        self.lowres.forward(hb), self.bucket_train_freq
                    )
                pos = b > 0
                if pos.any():
                    loss_high = self._highres_loss(xb[pos], hb[pos], b[pos], yb[pos])
                    if lambda_mean > 0 and self.mean_head is not None:
                        loss_mean = self.mean_head.loss(hb[pos], yb[pos])

            loss = (
                lambda_low * loss_low
                + lambda_high * loss_high
                + lambda_zero * loss_zero
                + lambda_bucket_cal * loss_bucket_cal
                + lambda_mean * loss_mean
            )
            loss.backward()
            opt.step()
            totals["loss"] += loss.item()
            totals["low"] += loss_low.item()
            totals["high"] += loss_high.item()
            totals["zero"] += loss_zero.item()
            totals["bucket_cal"] += loss_bucket_cal.item()
            totals["mean"] += loss_mean.item()
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in totals.items()}

    @torch.no_grad()
    def sample(
        self,
        x: np.ndarray,
        k: int = 50,
        steps: int = 50,
        batch_size: int = 512,
    ) -> np.ndarray:
        self.eval()
        xt = to_tensor(x, self.device)
        if isinstance(self.highres, ZifmPositiveFM):
            tc = self._tail_config
            samples, _ = sample_y_multi_zifm_fm(
                self.encoder,
                self.lowres,
                self.highres,
                xt,
                k=k,
                steps=steps,
                stage=self.stage,
                zero_aux=self.zero_aux,
                batch_size=batch_size,
                mean_head=self.mean_head,
                tail_bin=self.tail_bin,
                hybrid_mean=self.hybrid_mean,
                mean_blend_common=float(tc.mean_blend_common) if tc else 0.0,
                mean_blend_tail=float(tc.mean_blend_tail) if tc else 0.0,
                tail_shape_scale=float(tc.tail_shape_scale) if tc else 1.0,
            )
        else:
            samples, _ = sample_y_multi(
                self.encoder,
                self.lowres,
                self.highres,
                xt,
                k=k,
                steps=steps,
                stage=self.stage,
                zero_aux=self.zero_aux,
                batch_size=batch_size,
                mean_head=self.mean_head,
            )
        return samples

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.spec.save(out_dir / "bin_edges.json")
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "encoder_name": self.encoder_name,
                "lowres": self.lowres.state_dict(),
                "highres": self.highres.state_dict(),
                "zero_aux": self.zero_aux.state_dict() if self.zero_aux else None,
                "x_dim": self.x_dim,
                "h_dim": self.encoder.out_dim,
                "stage": self.stage,
                "dual_tail_head": self.dual_tail_head,
                "tail_bin": self.tail_bin,
                "hybrid_mean": self.hybrid_mean,
                "mean_head": self.mean_head.state_dict() if self.mean_head else None,
                "highres_backend": self.highres_backend,
                "velocity_only": self.velocity_only,
                "zifm_hidden": (
                    self.highres.velocity.mlp.net[0].out_features
                    if isinstance(self.highres, ZifmPositiveFM)
                    else None
                ),
            },
            out_dir / "checkpoint.pt",
        )
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "stage": self.stage,
                    "n_classes": self.spec.n_classes,
                    "encoder_name": self.encoder_name,
                },
                indent=2,
            )
        )

    @classmethod
    def load(
        cls,
        out_dir: Path,
        device: torch.device | None = None,
        cfg: dict | None = None,
    ) -> ConditionalCascade:
        spec = BinSpec.load(out_dir / "bin_edges.json")
        ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        x_dim = int(ckpt["x_dim"])
        cfg = cfg or {}
        hidden = int(cfg.get("hidden", 128))

        if "encoder" in ckpt:
            encoder_name = ckpt.get("encoder_name", cfg.get("encoder", "mlp"))
            h_dim = int(ckpt.get("h_dim", hidden))
            tail_cfg = _tail_config_from_cfg(cfg)
            dual_tail = bool(ckpt.get("dual_tail_head", cfg.get("dual_tail_head", False)))
            tail_bin = int(ckpt.get("tail_bin", cfg.get("tail_bin", 4)))
            hybrid = bool(ckpt.get("hybrid_mean", cfg.get("hybrid_mean", False)))
            highres_backend = str(ckpt.get("highres_backend", cfg.get("highres_backend", "cfm")))
            zifm_hidden = int(ckpt.get("zifm_hidden", cfg.get("zifm_hidden", 256)))
            model = cls(
                x_dim,
                spec,
                hidden=hidden,
                h_dim=h_dim,
                encoder_name=encoder_name,
                device=device or torch.device("cpu"),
                tail_config=tail_cfg,
                dual_tail_head=dual_tail,
                tail_bin=tail_bin,
                hybrid_mean=hybrid,
                highres_backend=highres_backend,
                zifm_hidden=zifm_hidden,
                log_positive=bool(cfg.get("log_positive", True)),
                zifm_condition_mode=str(cfg.get("zifm_condition_mode", "x_only")),
            )
            model.encoder.load_state_dict(ckpt["encoder"])
        else:
            model = cls(
                x_dim,
                spec,
                hidden=hidden,
                encoder_name="identity",
                device=device or torch.device("cpu"),
                tail_config=_tail_config_from_cfg(cfg),
                highres_backend=str(cfg.get("highres_backend", "cfm")),
            )

        model.lowres.load_state_dict(ckpt["lowres"])
        model.highres.load_state_dict(ckpt["highres"])
        if ckpt.get("zero_aux") and model.zero_aux:
            model.zero_aux.load_state_dict(ckpt["zero_aux"])
        if ckpt.get("mean_head") and model.mean_head:
            model.mean_head.load_state_dict(ckpt["mean_head"])
        return model


def _xy(split) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(split, dict):
        return split["x"], split["y"]
    return split[0], split[1]


def _tail_config_from_cfg(cfg: dict) -> TailConfig:
    return TailConfig(
        tail_scale=float(cfg.get("tail_scale", 1.0)),
        tail_weight_power=float(cfg.get("tail_weight_power", 0.0)),
        bucket_loss_weights=cfg.get("bucket_loss_weights"),
        dual_tail_head=bool(cfg.get("dual_tail_head", False)),
        tail_bin=int(cfg.get("tail_bin", 4)),
        hybrid_mean=bool(cfg.get("hybrid_mean", False)),
        mean_blend_common=float(cfg.get("mean_blend_common", 0.0)),
        mean_blend_tail=float(cfg.get("mean_blend_tail", 0.0)),
        tail_shape_scale=float(cfg.get("tail_shape_scale", 1.0)),
    )


def _compute_bucket_train_freq(y_train: np.ndarray, spec: BinSpec) -> torch.Tensor:
    b = assign_bins(y_train, spec)
    n_cls = spec.n_classes
    counts = np.bincount(b.astype(int), minlength=n_cls).astype(float)
    return torch.as_tensor(counts, dtype=torch.float32)


def _compute_lowres_class_weights(y_train: np.ndarray, spec: BinSpec) -> torch.Tensor | None:
    b = assign_bins(y_train, spec)
    n_cls = spec.n_classes
    if spec.stage == "1a":
        b = b[b > 0] - 1
        n_cls = spec.n_positive_bins
    counts = np.bincount(b.astype(int), minlength=n_cls).astype(float)
    counts = np.maximum(counts, 1.0)
    inv = 1.0 / counts
    inv = inv / inv.sum() * n_cls
    return torch.as_tensor(inv, dtype=torch.float32)


def _tail_replay_indices(y_train: np.ndarray, frac: float = 0.1) -> np.ndarray:
    y = y_train.reshape(-1)
    pos = np.where(y > 0)[0]
    if len(pos) == 0:
        return np.array([], dtype=np.int64)
    thresh = np.quantile(y[pos], 1.0 - frac)
    return np.where(y >= thresh)[0]


def build_model_from_splits(
    splits: dict[str, Any],
    stage: str,
    cfg: dict | None = None,
    n_positive_bins: int = 4,
    hidden: int = 128,
    device: torch.device | None = None,
) -> ConditionalCascade:
    cfg = cfg or {}
    x_train, y_train = _xy(splits["train"])
    spec = fit_bin_spec(y_train, stage=stage, n_positive_bins=n_positive_bins)  # type: ignore
    x_dim = x_train.shape[1]

    encoder_name = str(cfg.get("encoder", "identity"))
    tail_cfg = _tail_config_from_cfg(cfg)

    lowres_cw = None
    if cfg.get("lowres_class_weights", False):
        lowres_cw = _compute_lowres_class_weights(y_train, spec)

    replay_frac = float(cfg.get("tail_replay_batch_frac", 0.0))
    replay_idx = None
    if replay_frac > 0:
        replay_idx = _tail_replay_indices(y_train, frac=float(cfg.get("tail_top_frac", 0.1)))

    bucket_freq = _compute_bucket_train_freq(y_train, spec)
    dual_tail = bool(cfg.get("dual_tail_head", False))
    tail_bin = int(cfg.get("tail_bin", spec.n_positive_bins))
    hybrid = bool(cfg.get("hybrid_mean", False))
    highres_backend = str(cfg.get("highres_backend", "cfm"))

    return ConditionalCascade(
        x_dim,
        spec,
        hidden=hidden,
        h_dim=int(cfg.get("h_dim", hidden)),
        encoder_name=encoder_name,
        device=device,
        label_smoothing=float(cfg.get("label_smoothing", 0.0)),
        tail_config=tail_cfg,
        lowres_class_weights=lowres_cw,
        tail_replay_frac=replay_frac,
        tail_replay_indices=replay_idx,
        bucket_train_freq=bucket_freq,
        dual_tail_head=dual_tail,
        tail_bin=tail_bin,
        hybrid_mean=hybrid,
        highres_backend=highres_backend,
        zifm_hidden=int(cfg.get("zifm_hidden", 256)),
        log_positive=bool(cfg.get("log_positive", True)),
        zifm_condition_mode=str(cfg.get("zifm_condition_mode", "x_only")),
    )


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    tail_oversample_frac: float = 0.0,
) -> DataLoader:
    x_t = torch.as_tensor(x, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32).unsqueeze(-1)
    ds = TensorDataset(x_t, y_t)

    sampler = None
    if shuffle and tail_oversample_frac > 0:
        yv = y.reshape(-1)
        w = np.ones(len(yv), dtype=np.float64)
        pos = yv > 0
        if pos.any():
            thresh = np.quantile(yv[pos], 0.9)
            w[yv >= thresh] *= 1.0 + tail_oversample_frac
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        shuffle = False

    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler)


def load_zifm_velocity_init(model: ConditionalCascade, ckpt_path: Path) -> None:
    """Initialize ZifmPositiveFM velocity from a ZIFM checkpoint."""
    if not isinstance(model.highres, ZifmPositiveFM):
        raise TypeError("load_zifm_velocity_init requires highres_backend=zifm")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "velocity" not in ckpt:
        raise KeyError(f"No 'velocity' in {ckpt_path}")
    model.highres.velocity.load_state_dict(ckpt["velocity"])


def set_velocity_only_training(model: ConditionalCascade, enabled: bool = True) -> None:
    """Freeze low-res / encoder; train FM like standalone ZIFM (y>0 mask)."""
    model.velocity_only = enabled
    if not enabled:
        for module in (model.encoder, model.lowres, model.zero_aux, model.mean_head, model.highres):
            if module is None:
                continue
            for p in module.parameters():
                p.requires_grad_(True)
        return
    for module in (model.encoder, model.lowres, model.zero_aux, model.mean_head):
        if module is None:
            continue
        for p in module.parameters():
            p.requires_grad_(False)
    if isinstance(model.highres, ZifmPositiveFM):
        for p in model.highres.parameters():
            p.requires_grad_(True)
    else:
        for p in model.highres.parameters():
            p.requires_grad_(True)


def build_train_optimizer(model: ConditionalCascade, cfg: dict) -> torch.optim.Optimizer:
    lr = float(cfg.get("velocity_lr", cfg.get("lr", 1e-3)))
    if model.velocity_only and isinstance(model.highres, ZifmPositiveFM):
        return torch.optim.Adam(model.highres.velocity.parameters(), lr=lr)
    return torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.get("lr", lr)),
    )


def setup_model_training(model: ConditionalCascade, cfg: dict, root: Path | None = None) -> None:
    """Apply velocity init, velocity-only mode, and related cfg flags."""
    root = root or Path(".")
    if cfg.get("velocity_init_checkpoint"):
        ckpt = root / cfg["velocity_init_checkpoint"]
        load_zifm_velocity_init(model, ckpt)
    if cfg.get("velocity_only", False):
        set_velocity_only_training(model, True)

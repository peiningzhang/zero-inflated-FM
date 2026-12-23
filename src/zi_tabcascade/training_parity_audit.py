"""Audit training parity: cascade ZifmPositiveFM vs standalone ZIFM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.data.loaders import load_dataset
from src.data.synthetic import make_loader as zifm_make_loader
from src.models.mlp import VelocityMLP
from src.zi_tabcascade.bins import assign_bins
from src.zi_tabcascade.model import ConditionalCascade, build_model_from_splits, make_loader, _xy
from src.zi_tabcascade.zifm_positive_fm import ZifmPositiveFM
from src.zifm.flow import cfm_loss
from src.zifm.frozen_sampler import FrozenZIFMSampler


@dataclass
class ParityItem:
    topic: str
    status: str  # match | mismatch | partial | n/a
    zifm: str
    cascade: str
    impact: str


def _adam_defaults() -> dict[str, Any]:
    o = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    d = o.defaults  # type: ignore[union-attr]
    return {
        "lr": d.get("lr"),
        "betas": d.get("betas"),
        "eps": d.get("eps"),
        "weight_decay": d.get("weight_decay"),
    }


def compare_training_configs(
    zifm_cfg: dict,
    cascade_cfg: dict,
    *,
    zifm_resume_meta: dict | None = None,
) -> list[ParityItem]:
    """Structured checklist vs user audit dimensions."""
    z_epochs = int(zifm_cfg.get("epochs", 0))
    if zifm_resume_meta:
        z_epochs = int(zifm_cfg.get("start_epoch", 0)) + int(zifm_resume_meta.get("extra_epochs", 0))

    items = [
        ParityItem(
            "condition_normalization (FM input)",
            "match",
            "Raw X from prepare_meps_arrays (sklearn StandardScaler + OHE); velocity(t,y,x) uses x directly",
            "ZifmPositiveFM.loss(x_pos, ...) uses same raw x, not encoder(h)",
            "none — FM path uses identical X",
        ),
        ParityItem(
            "encoder_side_path",
            "mismatch",
            "N/A (no encoder)",
            f"MLPEncoder h={cascade_cfg.get('h_dim')} for lowres only; no grad into velocity via x",
            "lowres trains on h; does not change FM input tensor",
        ),
        ParityItem(
            "positive_only_filter",
            "match",
            "cfm_loss(..., positive_only=True) masks y.squeeze(-1)>0",
            "stage 1b/2: pos=b>0 before loss; b=0 iff y<=0; ZifmPositiveFM also calls positive_only=True",
            "same training rows for MEPS stage 1b/2",
        ),
        ParityItem(
            "time_noise_sampling",
            "match",
            "t~U(0,1), y0~N(0,1), y_t=t*y+(1-t)*y0 in cfm_loss",
            "Same cfm_loss() code path",
            "per-step RNG differs across runs unless seed fixed",
        ),
        ParityItem(
            "target_scale_transform",
            "match",
            f"log1p(y/{zifm_cfg.get('tail_scale', 1)}), log_positive={zifm_cfg.get('log_positive')}",
            f"same via cfm_loss tail_scale={cascade_cfg.get('tail_scale')}",
            "none",
        ),
        ParityItem(
            "loss_reduction",
            "match",
            "F.mse_loss(pred_v, target_v) default mean",
            "identical",
            "none",
        ),
        ParityItem(
            "y_shape_broadcast",
            "match",
            "TensorDataset y.unsqueeze(-1) -> (B,1); squeeze in mask",
            "make_loader unsqueeze(-1); squeeze in mask",
            "none",
        ),
        ParityItem(
            "batch_size",
            "match" if int(zifm_cfg.get("batch_size", 0)) == int(cascade_cfg.get("batch_size", 0)) else "mismatch",
            str(zifm_cfg.get("batch_size")),
            str(cascade_cfg.get("batch_size")),
            "low if match",
        ),
        ParityItem(
            "velocity_hidden",
            "match" if int(zifm_cfg.get("hidden", 0)) == int(cascade_cfg.get("zifm_hidden", 0)) else "mismatch",
            str(zifm_cfg.get("hidden")),
            str(cascade_cfg.get("zifm_hidden")),
            "architecture width",
        ),
        ParityItem(
            "velocity_lr",
            "partial",
            f"resume lr={zifm_cfg.get('lr')} (sweep init often 0.001)",
            f"joint Adam lr={cascade_cfg.get('lr')} on all params",
            "cascade applies same lr to lowres+encoder+velocity",
        ),
        ParityItem(
            "optimizer_velocity",
            "partial",
            "Dedicated Adam(velocity.parameters())",
            "Shared Adam(model.parameters()); velocity grad only from loss_high",
            "per-param Adam state should still be separate",
        ),
        ParityItem(
            "optimizer_step_order",
            "partial",
            "gate.step() then velocity.step() sequential",
            "single backward on lambda_low*low+lambda_high*high",
            "velocity grad isolated; step order differs for lowres",
        ),
        ParityItem(
            "epochs_velocity_training",
            "mismatch",
            str(z_epochs),
            str(cascade_cfg.get("epochs")),
            "HIGH — transplant 120ep from scratch vs ZIFM ~120 sweep + 80 resume",
        ),
        ParityItem(
            "velocity_init",
            "mismatch",
            "meps_zifm_resume from sweep e120_tail20 weights",
            "random init at cascade build",
            "HIGH — primary weight divergence vs checkpoint",
        ),
        ParityItem(
            "weight_decay",
            "match",
            str(_adam_defaults()["weight_decay"]),
            "same PyTorch Adam default",
            "none",
        ),
        ParityItem(
            "lambda_cfm_high",
            "match",
            str(zifm_cfg.get("lambda_cfm", 1.0)),
            str(cascade_cfg.get("lambda_high", 1.0)),
            "none",
        ),
        ParityItem(
            "bucket_conditioning_fm",
            "n/a",
            "N/A",
            f"zifm_condition_mode={cascade_cfg.get('zifm_condition_mode', 'x_only')}",
            "x_only: bucket not fed to velocity; batch composition only via pos mask",
        ),
        ParityItem(
            "joint_lowres_loss",
            "mismatch",
            "N/A",
            f"lambda_low={cascade_cfg.get('lambda_low')} cross-entropy on all units",
            "HIGH — extra objective; alters training trajectory / early epochs",
        ),
        ParityItem(
            "cfm_epoch_metric",
            "partial",
            "cfm_loss weighted by full batch size in epoch mean",
            "high loss mean over batches (unweighted batch count)",
            "monitoring only, not gradient",
        ),
    ]
    return items


def verify_positive_mask_equivalence(y_train: np.ndarray, spec_stage: str, n_positive_bins: int) -> dict[str, Any]:
    from src.zi_tabcascade.bins import fit_bin_spec

    spec = fit_bin_spec(y_train, stage=spec_stage, n_positive_bins=n_positive_bins)  # type: ignore
    b = assign_bins(y_train, spec)
    y = y_train.reshape(-1)
    mask_y = y > 0
    mask_b = b > 0
    return {
        "n": int(len(y)),
        "n_positive_y": int(mask_y.sum()),
        "n_positive_b": int(mask_b.sum()),
        "masks_identical": bool(np.all(mask_y == mask_b)),
        "n_mismatch": int((mask_y != mask_b).sum()),
    }


@torch.no_grad()
def fixed_batch_cfm_loss(
    velocity: VelocityMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    log_positive: bool,
    tail_scale: float,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    return float(
        cfm_loss(
            velocity,
            x,
            y,
            positive_only=True,
            log_positive=log_positive,
            tail_scale=tail_scale,
        ).item()
    )


def fixed_batch_loss_gradient_parity(
    zifm_vel: VelocityMLP,
    transplant_vel: VelocityMLP,
    x_pos: torch.Tensor,
    y_pos: torch.Tensor,
    *,
    log_positive: bool,
    tail_scale: float,
    seed: int,
) -> dict[str, float]:
    """Same minibatch, same RNG: loss + velocity grad norm comparison."""
    torch.manual_seed(seed)
    zifm_vel.zero_grad(set_to_none=True)
    lz = cfm_loss(
        zifm_vel, x_pos, y_pos,
        positive_only=True, log_positive=log_positive, tail_scale=tail_scale,
    )
    lz.backward()
    gz = torch.nn.utils.clip_grad_norm_(zifm_vel.parameters(), float("inf"))

    torch.manual_seed(seed)
    transplant_vel.zero_grad(set_to_none=True)
    lt = cfm_loss(
        transplant_vel, x_pos, y_pos,
        positive_only=True, log_positive=log_positive, tail_scale=tail_scale,
    )
    lt.backward()
    gt = torch.nn.utils.clip_grad_norm_(transplant_vel.parameters(), float("inf"))

    return {
        "loss_zifm_ckpt": float(lz.item()),
        "loss_transplant_ckpt": float(lt.item()),
        "grad_norm_zifm_ckpt": float(gz),
        "grad_norm_transplant_ckpt": float(gt),
        "loss_ratio_transplant_over_zifm": float(lt.item() / max(lz.item(), 1e-8)),
    }


def cascade_highres_loss_on_batch(
    model: ConditionalCascade,
    xb: torch.Tensor,
    yb: torch.Tensor,
    seed: int,
) -> dict[str, float]:
    """Cascade _highres_loss vs direct cfm_loss on same positive rows."""
    torch.manual_seed(seed)
    model.zero_grad(set_to_none=True)
    b_np = assign_bins(yb.cpu().numpy(), model.spec)
    b = torch.as_tensor(b_np, device=xb.device, dtype=torch.long)
    pos = b > 0
    if not pos.any():
        return {"cascade_high": float("nan"), "direct_cfm": float("nan")}
    hr = model.highres
    lh = model._highres_loss(xb[pos], model.encode(xb[pos]), b[pos], yb[pos])
    torch.manual_seed(seed)
    if isinstance(hr, ZifmPositiveFM):
        ld = cfm_loss(
            hr.velocity,
            hr._cond_x(xb[pos], b[pos] if hr.bin_emb else None),
            yb[pos],
            positive_only=True,
            log_positive=hr.log_positive,
            tail_scale=hr.tail_scale,
        )
    else:
        ld = torch.tensor(float("nan"))
    return {
        "cascade_high": float(lh.item()),
        "direct_cfm": float(ld.item()),
        "abs_diff": float(abs(lh.item() - ld.item())),
    }


def run_training_parity_audit(
    cascade_cfg_path,
    cascade_run_dir,
    zifm_cfg_path,
    zifm_ckpt_path,
    zifm_cal_path,
    *,
    device: torch.device,
    batch_index: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    cascade_cfg_path = Path(cascade_cfg_path)
    cascade_run_dir = Path(cascade_run_dir)
    zifm_cfg_path = Path(zifm_cfg_path)
    zifm_ckpt_path = Path(zifm_ckpt_path)
    zifm_cal_path = Path(zifm_cal_path)
    root = cascade_cfg_path.resolve().parents[1]
    with open(cascade_cfg_path) as f:
        cascade_cfg = yaml.safe_load(f)
    with open(zifm_cfg_path) as f:
        zifm_cfg = yaml.safe_load(f)

    resume_meta = None
    meta_path = root / "runs/meps_zifm_resume/train_resume_meta.json"
    if meta_path.exists():
        import json
        resume_meta = json.loads(meta_path.read_text())

    items = compare_training_configs(zifm_cfg, cascade_cfg, zifm_resume_meta=resume_meta)

    loaded = load_dataset(cascade_cfg)
    x_tr, y_tr = _xy(loaded["splits"]["train"])
    mask_report = verify_positive_mask_equivalence(
        y_tr, cascade_cfg["stage"], int(cascade_cfg.get("n_positive_bins", 1))
    )

    model = ConditionalCascade.load(cascade_run_dir, device=device, cfg=cascade_cfg)
    zifm = FrozenZIFMSampler.from_run(
        root,
        zifm_cfg_path,
        zifm_ckpt_path,
        device,
        zifm_cal_path if zifm_cal_path.exists() else None,
    )

    loader = make_loader(x_tr, y_tr, int(cascade_cfg["batch_size"]), shuffle=False)
    zifm_loader = zifm_make_loader(x_tr, y_tr, int(zifm_cfg["batch_size"]), shuffle=False)
    xb, yb = next(iter(loader))
    xb_z, yb_z = next(iter(zifm_loader))
    xb, yb = xb.to(device), yb.to(device)
    xb_z, yb_z = xb_z.to(device), yb_z.to(device)

    tensor_parity = {
        "x_batch_max_abs_diff_zifm_vs_cascade_loader": float(
            (xb_z - xb).abs().max().cpu()
        ),
        "y_batch_max_abs_diff": float((yb_z - yb).abs().max().cpu()),
    }

    b_np = assign_bins(yb.cpu().numpy(), model.spec)
    pos = torch.as_tensor(b_np, device=device) > 0
    x_pos, y_pos = xb[pos], yb[pos]

    zifm_vel_train = VelocityMLP(x_pos.shape[1], hidden=zifm.velocity.mlp.net[0].out_features).to(device)
    zifm_vel_train.load_state_dict(zifm.velocity.state_dict())
    for p in zifm_vel_train.parameters():
        p.requires_grad_(True)

    loss_grad = fixed_batch_loss_gradient_parity(
        zifm_vel_train,
        model.highres.velocity,  # type: ignore[union-attr]
        x_pos,
        y_pos,
        log_positive=bool(cascade_cfg.get("log_positive", True)),
        tail_scale=float(cascade_cfg.get("tail_scale", 2.0)),
        seed=seed,
    )

    cascade_loss = cascade_highres_loss_on_batch(model, xb, yb, seed=seed)

    # Same weights, same loss: transplant velocity with zifm weights
    twin = VelocityMLP(x_pos.shape[1], hidden=model.highres.velocity.mlp.net[0].out_features).to(device)  # type: ignore
    twin.load_state_dict(zifm.velocity.state_dict())
    torch.manual_seed(seed)
    loss_twin = float(
        cfm_loss(
            twin, x_pos, y_pos,
            positive_only=True,
            log_positive=zifm.log_positive,
            tail_scale=zifm.tail_scale,
        ).item()
    )

    return {
        "checklist": [asdict(i) for i in items],
        "positive_mask": mask_report,
        "tensor_parity": tensor_parity,
        "fixed_batch_index": batch_index,
        "fixed_batch_seed": seed,
        "n_pos_in_batch": int(pos.sum().item()),
        "checkpoint_loss_grad": loss_grad,
        "cascade_vs_direct_cfm": cascade_loss,
        "cfm_loss_with_zifm_weights_on_batch": loss_twin,
        "final_transplant_high_loss_epoch": _read_final_high_loss(cascade_run_dir),
        "final_zifm_cfm_loss_epoch": _read_final_zifm_cfm(resume_meta),
        "root_causes_ranked": [
            "Velocity init: random (cascade) vs sweep e120_tail20 + resume (ZIFM checkpoint)",
            "Training length: 120 cascade epochs vs ~200 ZIFM velocity epochs",
            "Joint lambda_low * CE(lowres) trains alongside FM — different trajectory",
            "Not explained by: X scaling, cfm_loss math, y shape, bucket cond (x_only), transform audit",
        ],
    }


def _read_final_high_loss(run_dir) -> float | None:
    import json
    from pathlib import Path

    p = Path(run_dir) / "history.json"
    if not p.exists():
        return None
    h = json.loads(p.read_text())
    return float(h[-1].get("high", h[-1].get("cfm_loss"))) if h else None


def _read_final_zifm_cfm(resume_meta: dict | None) -> float | None:
    if not resume_meta or not resume_meta.get("history"):
        return None
    return float(resume_meta["history"][-1].get("cfm_loss"))


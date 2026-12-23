"""Gate / positive-FM diagnostics for ZI-TabCascade vs ZIFM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wasserstein_distance

from src.metrics.multi_sample import compute_multisample_metrics
from src.zi_tabcascade.bins import assign_bins
from src.zi_tabcascade.condition_encoder import to_tensor
from src.zi_tabcascade.highres_cfm import HighResCFM, sample_y_multi
from src.zi_tabcascade.model import ConditionalCascade
from src.zi_tabcascade.tail_calibration import TailCalibration
from src.zi_tabcascade.zifm_positive_fm import ZifmPositiveFM, sample_y_multi_zifm_fm
from src.zifm.flow import _inv_log_positive, _transform_positive, integrate_velocity
from src.zifm.frozen_sampler import FrozenZIFMSampler

SampleMode = Literal[
    "cascade_lowres",
    "oracle_gate",
    "zifm_gate",
    "positive_only",
    "zifm_baseline",
]


@dataclass
class TransformAudit:
    log_positive_match: bool
    tail_scale_match: bool
    forward_transform_max_abs_diff: float
    inverse_transform_max_abs_diff: float
    velocity_input_dim_transplant: int
    velocity_input_dim_zifm: int
    x_tensor_stats: dict[str, float]
    notes: list[str]


def audit_transform_parity(
    transplant: ZifmPositiveFM,
    zifm: FrozenZIFMSampler,
    x_batch: torch.Tensor,
    y_pos_batch: torch.Tensor,
) -> TransformAudit:
    """Check log/inverse transforms and conditioning layout."""
    notes: list[str] = []
    y = y_pos_batch.clamp(min=0)
    z_flow = _transform_positive(y, zifm.log_positive, zifm.tail_scale)
    z_trans = _transform_positive(y, transplant.log_positive, transplant.tail_scale)
    inv_flow = _inv_log_positive(z_flow, zifm.log_positive, zifm.tail_scale)
    inv_trans = transplant.inv_y(z_trans.unsqueeze(-1) if z_trans.dim() == 1 else z_trans)

    fwd_diff = float((z_flow - z_trans).abs().max().cpu())
    inv_diff = float((inv_flow.squeeze(-1) - inv_trans).abs().max().cpu())

    if transplant.log_positive != zifm.log_positive:
        notes.append("log_positive flag mismatch")
    if abs(transplant.tail_scale - zifm.tail_scale) > 1e-9:
        notes.append("tail_scale mismatch")

    vel_in_t = transplant.velocity.mlp.net[0].in_features
    vel_in_z = zifm.velocity.mlp.net[0].in_features
    if vel_in_t != vel_in_z:
        notes.append(f"velocity input dim transplant={vel_in_t} zifm={vel_in_z}")

    x_np = x_batch.detach().cpu().numpy()
    return TransformAudit(
        log_positive_match=transplant.log_positive == zifm.log_positive,
        tail_scale_match=abs(transplant.tail_scale - zifm.tail_scale) < 1e-9,
        forward_transform_max_abs_diff=fwd_diff,
        inverse_transform_max_abs_diff=inv_diff,
        velocity_input_dim_transplant=vel_in_t,
        velocity_input_dim_zifm=vel_in_z,
        x_tensor_stats={
            "mean": float(x_np.mean()),
            "std": float(x_np.std()),
            "min": float(x_np.min()),
            "max": float(x_np.max()),
        },
        notes=notes,
    )


def compute_positive_subset_metrics(
    y_true: np.ndarray,
    samples: np.ndarray,
    *,
    require_positive_draws: bool = True,
) -> dict[str, float]:
    """Pos.W / tail q on y_true>0 units only (generator-focused)."""
    y_true = y_true.reshape(-1)
    pos_mask = y_true > 0
    if pos_mask.sum() == 0:
        return {"n_positive_units": 0.0}

    y_pos = y_true[pos_mask]
    s_pos = samples[pos_mask]
    if require_positive_draws:
        s_flat = s_pos[s_pos > 0].reshape(-1)
    else:
        s_flat = s_pos.reshape(-1)

    out: dict[str, float] = {
        "n_positive_units": float(pos_mask.sum()),
        "positive_wasserstein_subset": float("nan"),
        "positive_tail_quantile_error_subset": float("nan"),
        "frac_zero_draws_on_positive_units": float((s_pos <= 0).mean()),
        "mean_draw_on_positive_units": float(s_pos.mean()),
    }
    if len(y_pos) > 1 and len(s_flat) > 1:
        out["positive_wasserstein_subset"] = float(wasserstein_distance(y_pos, s_flat))
    tail_errs = []
    for alpha in (0.9, 0.95, 0.99):
        if len(y_pos) > 0 and len(s_flat) > 0:
            tail_errs.append(
                abs(float(np.quantile(s_flat, alpha)) - float(np.quantile(y_pos, alpha)))
            )
    if tail_errs:
        out["positive_tail_quantile_error_subset"] = float(np.mean(tail_errs))
    return out


@torch.no_grad()
def _sample_zifm_fm_batch(
    highres: ZifmPositiveFM,
    x_rep: torch.Tensor,
    b_rep: torch.Tensor | None,
    steps: int,
) -> torch.Tensor:
    z = highres.sample_z(x_rep, b_rep if highres.bin_emb else None, steps=steps)
    return highres.inv_y(z)


@torch.no_grad()
def _sample_highres_cfm_batch(
    highres: HighResCFM,
    h_rep: torch.Tensor,
    b_rep: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    z = highres.sample_z(h_rep, b_rep, steps=steps)
    y = torch.expm1(z).clamp(min=0).squeeze(-1)
    scale = highres.tail.tail_scale
    if scale != 1.0:
        y = y * scale
    return y


@torch.no_grad()
def sample_multisample(
    model: ConditionalCascade,
    x: np.ndarray,
    y_true: np.ndarray | None,
    *,
    k: int,
    steps: int,
    mode: SampleMode,
    zifm: FrozenZIFMSampler | None = None,
    batch_size: int = 512,
    tail_cal: TailCalibration | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Draw (n, k) samples under alternate gate / mixing protocols.

    y_true required for oracle_gate; zifm required for zifm_gate / zifm_baseline.
    """
    model.eval()
    xt = to_tensor(x, model.device)
    n = xt.shape[0]
    y_true_np = None if y_true is None else np.asarray(y_true).reshape(-1)

    if mode == "zifm_baseline":
        if zifm is None:
            raise ValueError("zifm_baseline requires FrozenZIFMSampler")
        samples, p0 = zifm.sample_numpy(xt, n_draws=k, steps=steps)
        return samples, {"gate_p0": p0, "mode": mode}

    chunks: list[np.ndarray] = []
    meta: dict[str, Any] = {"mode": mode, "_tail_cal": tail_cal}
    is_zifm_fm = isinstance(model.highres, ZifmPositiveFM)
    is_cfm = isinstance(model.highres, HighResCFM)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = xt[start:end]
        hb = model.encode(xb)
        nb = xb.shape[0]
        k_rep = k
        h_rep = hb.repeat_interleave(k_rep, dim=0)
        x_rep = xb.repeat_interleave(k_rep, dim=0)

        if mode == "positive_only":
            if is_zifm_fm:
                y = _sample_zifm_fm_batch(model.highres, x_rep, None, steps)
            elif is_cfm:
                b_dummy = torch.ones(x_rep.shape[0], device=xb.device, dtype=torch.long)
                y = _sample_highres_cfm_batch(model.highres, h_rep, b_dummy, steps)
            else:
                raise TypeError(f"Unsupported highres type {type(model.highres)}")
            y_mat = y.view(nb, k_rep)
            chunks.append(y_mat.cpu().numpy())
            continue

        if mode == "oracle_gate":
            if y_true_np is None:
                raise ValueError("oracle_gate requires y_true")
            yb = y_true_np[start:end]
            is_pos_unit = yb > 0
            b_true = assign_bins(yb, model.spec)
            b_rep = torch.as_tensor(
                np.repeat(b_true, k_rep), device=xb.device, dtype=torch.long
            )
            if is_zifm_fm:
                y = _sample_zifm_fm_batch(model.highres, x_rep, b_rep if model.highres.bin_emb else None, steps)
            elif is_cfm:
                y = _sample_highres_cfm_batch(model.highres, h_rep, b_rep, steps)
            else:
                raise TypeError(f"Unsupported highres type {type(model.highres)}")
            is_pos_rep = torch.as_tensor(
                np.repeat(is_pos_unit, k_rep), device=xb.device
            )
            y = torch.where(is_pos_rep, y, torch.zeros_like(y))
            chunks.append(y.view(nb, k_rep).cpu().numpy())
            continue

        if mode == "zifm_gate":
            if zifm is None:
                raise ValueError("zifm_gate requires FrozenZIFMSampler")
            if not is_zifm_fm:
                raise TypeError("zifm_gate requires ZifmPositiveFM highres")
            from src.zi_tabcascade.zifm_gated_sample import sample_y_multisample_zifm_gate

            tail_cal = meta.get("_tail_cal")
            block_y, block_p0 = sample_y_multisample_zifm_gate(
                model.highres,
                xb,
                zifm,
                k=k_rep,
                steps=steps,
                batch_size=nb,
                device=xb.device,
                tail_cal=tail_cal,
            )
            chunks.append(block_y)
            meta.setdefault("gate_p0", []).append(block_p0)
            continue

        if mode == "cascade_lowres":
            if is_zifm_fm:
                samples, p0_aux = sample_y_multi_zifm_fm(
                    model.encoder,
                    model.lowres,
                    model.highres,
                    xb,
                    k=k_rep,
                    steps=steps,
                    stage=model.stage,
                    zero_aux=model.zero_aux,
                    batch_size=nb,
                )
                chunks.append(samples)
                if p0_aux is not None:
                    meta.setdefault("zero_aux_p0", []).append(p0_aux)
            else:
                samples, _ = sample_y_multi(
                    model.encoder,
                    model.lowres,
                    model.highres,
                    xb,
                    k=k_rep,
                    steps=steps,
                    stage=model.stage,
                    zero_aux=model.zero_aux,
                    batch_size=nb,
                    mean_head=model.mean_head,
                )
                chunks.append(samples)
            continue

        raise ValueError(f"Unknown mode {mode}")

    out = np.concatenate(chunks, axis=0)
    if "zero_aux_p0" in meta:
        meta["zero_aux_p0"] = np.concatenate(meta["zero_aux_p0"])
    if "gate_p0" in meta:
        meta["gate_p0"] = np.concatenate(meta["gate_p0"])
    return out, meta


def evaluate_sampling_mode(
    model: ConditionalCascade,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    k: int,
    steps: int,
    mode: SampleMode,
    zifm: FrozenZIFMSampler | None = None,
) -> dict[str, Any]:
    """Full + positive-subset metrics for one sampling mode."""
    samples, meta = sample_multisample(
        model,
        x_test,
        y_test,
        k=k,
        steps=steps,
        mode=mode,
        zifm=zifm,
    )
    gate_p0 = None
    if zifm is not None and mode == "zifm_gate":
        gate_p0 = zifm.prob_zero(to_tensor(x_test, model.device)).cpu().numpy()
    elif mode == "cascade_lowres" and model.zero_aux is not None:
        gate_p0 = model.zero_aux.prob_zero(model.encode(to_tensor(x_test, model.device))).cpu().numpy()

    full = compute_multisample_metrics(y_test, samples, gate_p0=gate_p0, x=x_test)
    pos_only = compute_positive_subset_metrics(y_test, samples, require_positive_draws=True)

    pos_gen = compute_positive_generator_metrics(
        model, x_test, y_test, k=k, steps=steps, zifm=zifm
    )
    if mode == "positive_only":
        pos_gen["joint_positive_subset"] = compute_positive_subset_metrics(
            y_test, samples, require_positive_draws=False
        )

    return {
        "mode": mode,
        "full": full,
        "positive_subset": pos_only,
        "positive_generator": pos_gen,
        "meta": meta,
    }


@torch.no_grad()
def compute_positive_generator_metrics(
    model: ConditionalCascade,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    k: int,
    steps: int,
    zifm: FrozenZIFMSampler | None = None,
) -> dict[str, float]:
    """
    Compare positive draws on y_true>0 units only (no zero mixing).

    Includes transplant FM vs frozen ZIFM velocity (if provided).
    """
    y_test = y_test.reshape(-1)
    pos_mask = y_test > 0
    if pos_mask.sum() == 0:
        return {"n_positive_units": 0.0}

    x_pos = to_tensor(x_test[pos_mask], model.device)
    n_pos = x_pos.shape[0]

    out: dict[str, float] = {"n_positive_units": float(n_pos)}

    if isinstance(model.highres, ZifmPositiveFM):
        x_rep = x_pos.repeat_interleave(k, dim=0)
        y_t = _sample_zifm_fm_batch(model.highres, x_rep, None, steps)
        s_trans = y_t.view(n_pos, k).cpu().numpy()
        y_pos = y_test[pos_mask]
        s_flat = s_trans.reshape(-1)
        if len(y_pos) > 1 and len(s_flat) > 1:
            out["transplant_pos_wass"] = float(wasserstein_distance(y_pos, s_flat))
        tail_errs = []
        for alpha in (0.9, 0.95, 0.99):
            tail_errs.append(
                abs(float(np.quantile(s_flat, alpha)) - float(np.quantile(y_pos, alpha)))
            )
        out["transplant_pos_tail_q"] = float(np.mean(tail_errs))

    if zifm is not None:
        s_zifm = zifm.sample_positive_base(x_pos, n_draws=k, steps=steps).cpu().numpy()
        y_pos = y_test[pos_mask]
        s_flat = s_zifm.reshape(-1)
        if len(y_pos) > 1 and len(s_flat) > 1:
            out["zifm_checkpoint_pos_wass"] = float(wasserstein_distance(y_pos, s_flat))
        tail_errs = []
        for alpha in (0.9, 0.95, 0.99):
            tail_errs.append(
                abs(float(np.quantile(s_flat, alpha)) - float(np.quantile(y_pos, alpha)))
            )
        out["zifm_checkpoint_pos_tail_q"] = float(np.mean(tail_errs))

    if isinstance(model.highres, ZifmPositiveFM) and zifm is not None:
        out["pos_wass_gap_transplant_minus_zifm_ckpt"] = float(
            out.get("transplant_pos_wass", float("nan"))
            - out.get("zifm_checkpoint_pos_wass", float("nan"))
        )

    return out


def run_gate_fm_diagnostic(
    model: ConditionalCascade,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    k: int,
    steps: int,
    zifm: FrozenZIFMSampler,
    modes: list[SampleMode] | None = None,
) -> dict[str, Any]:
    """Run all gate/FM diagnostic modes + transform audit."""
    modes = modes or [
        "cascade_lowres",
        "oracle_gate",
        "zifm_gate",
        "positive_only",
        "zifm_baseline",
    ]
    report: dict[str, Any] = {
        "k": k,
        "steps": steps,
        "stage": model.stage,
        "highres_backend": model.highres_backend,
        "modes": {},
    }

    if isinstance(model.highres, ZifmPositiveFM):
        xa = to_tensor(x_test[:512], model.device)
        ya = torch.as_tensor(y_test[:512], device=model.device, dtype=torch.float32)
        pos = ya > 0
        if pos.any():
            report["transform_audit"] = asdict(
                audit_transform_parity(
                    model.highres,
                    zifm,
                    xa[pos],
                    ya[pos].unsqueeze(-1),
                )
            )
        else:
            report["transform_audit"] = {"notes": ["no positive units in audit batch"]}

    xt = to_tensor(x_test, model.device)
    with torch.no_grad():
        logits_low = model.lowres.forward(model.encode(xt))
        p0_low = torch.softmax(logits_low, dim=-1)[:, 0].cpu().numpy()
    p0_zifm = zifm.prob_zero(xt).cpu().numpy()
    y0 = (y_test <= 0).astype(float)
    report["gate_comparison"] = {
        "p0_true": float(y0.mean()),
        "p0_lowres_class0": float(p0_low.mean()),
        "p0_zifm": float(p0_zifm.mean()),
        "brier_lowres": float(np.mean((p0_low - y0) ** 2)),
        "brier_zifm": float(np.mean((p0_zifm - y0) ** 2)),
    }

    for mode in modes:
        if mode == "zifm_baseline":
            ev = evaluate_sampling_mode(
                model, x_test, y_test, k=k, steps=steps, mode=mode, zifm=zifm
            )
        else:
            ev = evaluate_sampling_mode(
                model, x_test, y_test, k=k, steps=steps, mode=mode, zifm=zifm
            )
        report["modes"][mode] = {
            "full": ev["full"],
            "positive_subset": ev["positive_subset"],
            "positive_generator": ev.get("positive_generator", {}),
        }

    return report


def summarize_mode_table(report: dict[str, Any]) -> str:
    """Compact text table for logging."""
    lines = ["mode | Pos.W (full) | Pos.W (y>0 subset) | tail_q | zero_pool"]
    for mode, block in report.get("modes", {}).items():
        full = block.get("full", {})
        sub = block.get("positive_subset", {})
        lines.append(
            f"{mode:16} | {full.get('positive_wasserstein', float('nan')):8.1f} "
            f"| {sub.get('positive_wasserstein_subset', float('nan')):8.1f} "
            f"| {full.get('positive_tail_quantile_error', float('nan')):8.1f} "
            f"| {full.get('zero_mass_error_pooled', float('nan')):.4f}"
        )
    gen = report.get("modes", {}).get("cascade_lowres", {}).get("positive_generator", {})
    if gen:
        lines.append("--- positive generator (y>0 units, no zero mix) ---")
        for key, val in gen.items():
            if isinstance(val, float):
                lines.append(f"  {key}: {val:.2f}" if abs(val) > 10 else f"  {key}: {val:.4g}")
    if "transform_audit" in report:
        ta = report["transform_audit"]
        lines.append(
            f"transform audit: fwd_diff={ta.get('forward_transform_max_abs_diff', 'n/a')} "
            f"inv_diff={ta.get('inverse_transform_max_abs_diff', 'n/a')}"
        )
    return "\n".join(lines)

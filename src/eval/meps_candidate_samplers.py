"""Loaders and samplers for MEPS final candidate evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.zifm.cond_residual import load_cond_residual_ckpt, sample_cond_residual_multi
from src.zifm.flow import gate_prob_zero, sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.hybrid_conservative import (
    blend_cached_samples,
    load_hybrid_models,
    sample_hybrid_positive_cache,
)
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class CandidateSpec:
    id: str
    name: str
    config: Path
    run_dir: Path
    sampler: str
    k: int = 200
    sample_steps: int = 50
    cond_steps: int = 50
    dist_steps: int = 20
    w_dist: float = 0.4
    blend_mode: str = "draw_split"
    gate_shared_with: str | None = None
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)


class CandidateRunner:
    def __init__(self, root: Path, device: torch.device):
        self.root = root
        self.device = device

    def _load_cfg(self, spec: CandidateSpec) -> dict:
        with open(self.root / spec.config) as f:
            return yaml.safe_load(f)

    def _gate_cal_path(self, spec: CandidateSpec) -> Path:
        cfg = self._load_cfg(spec)
        run_dir = self.root / spec.run_dir
        if spec.sampler == "hybrid":
            cond_cfg = yaml.safe_load(open(self.root / cfg["cond_config"]))
            run_dir = self.root / cond_cfg["run_dir"]
        cal = run_dir / "gate_calibration.json"
        if spec.id == "dist_ft" and not cal.exists():
            cal = self.root / cfg["init_run_dir"] / "gate_calibration.json"
        return cal

    def gate_p0(self, spec: CandidateSpec, x: np.ndarray) -> np.ndarray:
        key = "gate_p0"
        if key in spec._cache and spec._cache.get("_x_id") == id(x):
            return spec._cache[key]
        cal = GateCalibration.load(self._gate_cal_path(spec))
        if spec.sampler == "cond_residual":
            bundle = self._load_cond(spec)
            gate = bundle["gate"]
        elif spec.sampler == "hybrid":
            bundle = self._load_hybrid(spec)
            gate = bundle["cond_gate"]
        else:
            bundle = self._load_zifm(spec)
            gate = bundle["gate"]
        gate.eval()
        x_t = torch.from_numpy(x).to(self.device)
        with torch.no_grad():
            p0 = gate_prob_zero(gate, x_t, cal).cpu().numpy()
        spec._cache[key] = p0
        spec._cache["_x_id"] = id(x)
        return p0

    def _load_zifm(self, spec: CandidateSpec) -> dict:
        if "zifm" in spec._cache:
            return spec._cache["zifm"]
        cfg = self._load_cfg(spec)
        run_dir = self.root / spec.run_dir
        init_cfg = cfg
        init_path = run_dir / "config.yaml"
        if init_path.exists():
            init_cfg = {**cfg, **yaml.safe_load(open(init_path))}
        gate, velocity, meta = load_zifm_from_checkpoint(run_dir / "checkpoint.pt", init_cfg, self.device)
        log_t = load_log_transform(init_cfg, run_dir=run_dir, checkpoint_meta=meta)
        cal = GateCalibration.load(self._gate_cal_path(spec))
        bundle = {
            "gate": gate,
            "velocity": velocity,
            "cfg": init_cfg,
            "log_transform": log_t,
            "calibration": cal,
        }
        spec._cache["zifm"] = bundle
        return bundle

    def _load_cond(self, spec: CandidateSpec) -> dict:
        if "cond" in spec._cache:
            return spec._cache["cond"]
        cfg = self._load_cfg(spec)
        run_dir = self.root / spec.run_dir
        hidden = int(cfg.get("hidden", 256))
        gate, velocity, moment, meta = load_cond_residual_ckpt(
            run_dir / "checkpoint.pt", self.device, hidden
        )
        cal = GateCalibration.load(run_dir / "gate_calibration.json")
        bundle = {
            "gate": gate,
            "velocity": velocity,
            "moment": moment,
            "scale": float(meta.get("tail_scale", cfg.get("tail_scale", 2.0))),
            "r_tail_scale": float(meta.get("inference_r_tail_scale", 1.0)),
            "calibration": cal,
        }
        spec._cache["cond"] = bundle
        return bundle

    def _load_hybrid(self, spec: CandidateSpec) -> dict:
        if "hybrid" in spec._cache:
            return spec._cache["hybrid"]
        cfg = self._load_cfg(spec)
        cond_cfg = yaml.safe_load(open(self.root / cfg["cond_config"]))
        dist_cfg = yaml.safe_load(open(self.root / cfg["dist_config"]))
        models = load_hybrid_models(cond_cfg, dist_cfg, self.device, self.root)
        spec._cache["hybrid"] = models
        return models

    def sample(
        self,
        spec: CandidateSpec,
        x: np.ndarray,
        seed: int,
        k: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, dict]:
        k = k or spec.k
        set_seed(seed)
        x_t = torch.from_numpy(x).to(self.device)
        t0 = time.perf_counter()

        if spec.sampler == "zifm":
            b = self._load_zifm(spec)
            cfg = b["cfg"]
            samples, p0 = sample_zifm_multi(
                b["gate"],
                b["velocity"],
                x_t,
                k=k,
                steps=spec.sample_steps,
                log_transform=b["log_transform"],
                log_positive=bool(cfg.get("log_positive", False)),
                tail_scale=float(cfg.get("tail_scale", 2.0)),
                calibration=b["calibration"],
            )
            meta = {"k": k, "sample_steps": spec.sample_steps, "sampler": "zifm"}
        elif spec.sampler == "cond_residual":
            b = self._load_cond(spec)
            samples, p0 = sample_cond_residual_multi(
                b["gate"],
                b["velocity"],
                b["moment"],
                x_t,
                k,
                spec.sample_steps,
                b["scale"],
                b["calibration"],
                r_tail_scale=b["r_tail_scale"],
            )
            meta = {"k": k, "sample_steps": spec.sample_steps, "sampler": "cond_residual"}
        elif spec.sampler == "hybrid":
            b = self._load_hybrid(spec)
            cfg = self._load_cfg(spec)
            y_cond, y_dist, u_gate, p0 = sample_hybrid_positive_cache(
                b["cond_gate"],
                b["cond_velocity"],
                b["cond_moment"],
                b["dist_velocity"],
                x_t,
                k=k,
                cond_steps=spec.cond_steps,
                dist_steps=spec.dist_steps,
                scale=b["scale"],
                cond_cal=b["cond_cal"],
                dist_log_transform=b["dist_log_transform"],
                dist_log_positive=b["dist_log_positive"],
                dist_tail_scale=b["dist_tail_scale"],
                r_tail_scale=float(cfg.get("r_tail_scale", 1.0)),
                seed=seed,
            )
            samples = blend_cached_samples(
                y_cond, y_dist, u_gate, p0, spec.w_dist, mode=spec.blend_mode
            )
            meta = {
                "k": k,
                "cond_steps": spec.cond_steps,
                "dist_steps": spec.dist_steps,
                "w_dist": spec.w_dist,
                "blend_mode": spec.blend_mode,
                "sampler": "hybrid",
            }
        else:
            raise ValueError(spec.sampler)

        elapsed = time.perf_counter() - t0
        meta["sampling_sec"] = elapsed
        meta["sec_per_draw"] = elapsed / (len(x) * k)
        return samples, p0, elapsed, meta


def spec_from_dict(root: Path, d: dict) -> CandidateSpec:
    return CandidateSpec(
        id=d["id"],
        name=d["name"],
        config=Path(d["config"]),
        run_dir=Path(d["run_dir"]),
        sampler=d["sampler"],
        k=int(d.get("k", 200)),
        sample_steps=int(d.get("sample_steps", 50)),
        cond_steps=int(d.get("cond_steps", 50)),
        dist_steps=int(d.get("dist_steps", 20)),
        w_dist=float(d.get("w_dist", 0.4)),
        blend_mode=str(d.get("blend_mode", "draw_split")),
        gate_shared_with=d.get("gate_shared_with"),
    )

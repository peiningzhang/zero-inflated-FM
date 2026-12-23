"""Sample generative models trained on synthetic benchmark cells."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from src.zifm.cond_residual import load_cond_residual_ckpt, sample_cond_residual_multi
from src.zifm.flow import sample_zifm_multi
from src.zifm.gate_calibration import GateCalibration
from src.zifm.hybrid_conservative import (
    blend_cached_samples,
    load_hybrid_models,
    sample_hybrid_positive_cache,
)
from src.zifm.nets import load_zifm_from_checkpoint
from src.zifm.positive_transform import load_log_transform


class SyntheticCellRunner:
    def __init__(self, root: Path, cell_dir: Path, device: torch.device) -> None:
        self.root = root
        self.cell_dir = cell_dir
        self.device = device

    def _merged_cfg(self, run_dir: Path, extra: dict | None = None) -> dict:
        cfg_path = run_dir / "config.yaml"
        cfg = yaml.safe_load(cfg_path.open()) if cfg_path.exists() else {}
        if extra:
            cfg = {**cfg, **extra}
        return cfg

    def _load_zifm(self, run_dir: Path):
        cfg = self._merged_cfg(run_dir)
        ckpt_path = run_dir / "checkpoint.pt"
        gate, velocity, ckpt_meta = load_zifm_from_checkpoint(ckpt_path, cfg, self.device)
        log_transform = load_log_transform(cfg, run_dir=run_dir, checkpoint_meta=ckpt_meta)
        cal_path = run_dir / "gate_calibration.json"
        if not cal_path.exists() and cfg.get("init_run_dir"):
            init_cal = self.root / cfg["init_run_dir"] / "gate_calibration.json"
            cal_path = init_cal if init_cal.exists() else cal_path
        cal = GateCalibration.load(cal_path) if cal_path.exists() else None
        return gate, velocity, cfg, log_transform, cal

    def _load_cond(self, run_dir: Path) -> dict:
        cfg = self._merged_cfg(run_dir)
        hidden = int(cfg.get("hidden", 128))
        gate, velocity, moment, meta = load_cond_residual_ckpt(
            run_dir / "checkpoint.pt", self.device, hidden
        )
        cal_path = run_dir / "gate_calibration.json"
        cal = GateCalibration.load(cal_path) if cal_path.exists() else None
        return {
            "gate": gate,
            "velocity": velocity,
            "moment": moment,
            "scale": float(meta.get("tail_scale", cfg.get("tail_scale", 1.0))),
            "r_tail_scale": float(meta.get("inference_r_tail_scale", 1.0)),
            "calibration": cal,
            "cfg": cfg,
        }

    def _load_hybrid(self, w_dist: float) -> dict:
        cond_dir = self.cell_dir / "cond_residual"
        dist_dir = self.cell_dir / "dist_ft"
        cond_cfg = self._merged_cfg(cond_dir)
        dist_cfg = self._merged_cfg(dist_dir)
        models = load_hybrid_models(cond_cfg, dist_cfg, self.device, self.root)
        models["w_dist"] = w_dist
        models["cond_cfg"] = cond_cfg
        models["dist_cfg"] = dist_cfg
        return models

    def sample_resume(self, x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        run_dir = self.cell_dir / "resume"
        gate, velocity, cfg, log_transform, cal = self._load_zifm(run_dir)
        torch.manual_seed(seed)
        x_t = torch.from_numpy(x).to(self.device)
        samples, p0 = sample_zifm_multi(
            gate, velocity, x_t, k=k,
            steps=int(cfg.get("sample_steps", 50)),
            log_positive=bool(cfg.get("log_positive", False)),
            tail_scale=float(cfg.get("tail_scale", 1.0)),
            log_transform=log_transform,
            calibration=cal,
        )
        return samples, p0

    def sample_cond_residual(self, x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        b = self._load_cond(self.cell_dir / "cond_residual")
        torch.manual_seed(seed)
        x_t = torch.from_numpy(x).to(self.device)
        samples, p0 = sample_cond_residual_multi(
            b["gate"], b["velocity"], b["moment"], x_t, k=k,
            steps=int(b["cfg"].get("sample_steps", 50)),
            scale=b["scale"],
            r_tail_scale=b["r_tail_scale"],
            calibration=b["calibration"],
        )
        return samples, p0

    def sample_dist_ft(self, x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        run_dir = self.cell_dir / "dist_ft"
        gate, velocity, cfg, log_transform, cal = self._load_zifm(run_dir)
        torch.manual_seed(seed)
        x_t = torch.from_numpy(x).to(self.device)
        samples, p0 = sample_zifm_multi(
            gate, velocity, x_t, k=k,
            steps=int(cfg.get("sample_steps", 50)),
            log_positive=bool(cfg.get("log_positive", True)),
            tail_scale=float(cfg.get("tail_scale", 1.0)),
            log_transform=log_transform,
            calibration=cal,
        )
        return samples, p0

    def sample_hybrid(
        self,
        x: np.ndarray,
        k: int,
        seed: int,
        w_dist: float = 0.4,
        blend_mode: str = "draw_split",
        dist_steps: int = 20,
    ) -> tuple[np.ndarray, np.ndarray]:
        b = self._load_hybrid(w_dist)
        x_t = torch.from_numpy(x).to(self.device)
        y_cond, y_dist, u_gate, p0 = sample_hybrid_positive_cache(
            b["cond_gate"],
            b["cond_velocity"],
            b["cond_moment"],
            b["dist_velocity"],
            x_t,
            k=k,
            cond_steps=int(b["cond_cfg"].get("sample_steps", 50)),
            dist_steps=dist_steps,
            scale=b["scale"],
            cond_cal=b["cond_cal"],
            dist_log_transform=b["dist_log_transform"],
            dist_log_positive=b["dist_log_positive"],
            dist_tail_scale=b["dist_tail_scale"],
            r_tail_scale=float(b["cond_cfg"].get("r_tail_scale", 1.0)),
            seed=seed,
        )
        samples = blend_cached_samples(y_cond, y_dist, u_gate, p0, w_dist, mode=blend_mode)
        return samples, p0

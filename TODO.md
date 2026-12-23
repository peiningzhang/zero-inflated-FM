# TODO

## Setup

- [x] Confirm available conda environments on the HPC.
- [x] Create or select a Python environment for ZIFM experiments.
- [x] Initialize code structure under this directory.
- [x] Decide where MEPS and precipitation data should be stored or linked.

## Literature and Baselines

- [x] Collect MEPS healthcare expenditure SOTA prediction/modeling results.
- [x] Record reported dataset years, splits, metrics, and best methods.
- [x] Identify strongest MEPS baselines: two-part models, Tweedie, Super Learner, XGBoost/RF/GBM.
- [x] Full SOTA table in `docs/LITERATURE_MEPS.md`.

## Data

- [x] Implement synthetic zero-inflated LogNormal benchmark.
- [x] Prepare MEPS healthcare expenditure dataset.
- [x] Identify and prepare a simple precipitation dataset.

## Method

- [x] Implement zero gate.
- [x] Implement positive-value conditional flow matching.
- [x] Implement sampling pipeline.
- [x] Implement vanilla conditional flow matching baseline.
- [x] `lambda_gate`, `lambda_cfm`, `tail_scale` for MEPS training.

## Metrics

- [x] Zero-mass error.
- [x] Subgroup zero-mass error.
- [x] Positive Wasserstein distance.
- [x] Tail quantile error.
- [x] Sampling time and number of function evaluations.
- [x] Multi-sample: conditional mean/quantile, gate calibration (`src/metrics/multi_sample.py`).

## Experiments

- [x] Run first synthetic benchmark.
- [x] Run first MEPS baseline comparison.
- [x] Run ZIFM versus vanilla CFM on synthetic data.
- [x] Save all command lines and result paths in `LOG.md`.
- [x] Run ZIFM / vanilla CFM on precipitation benchmark.
- [x] MEPS multi-sample evaluation (K=20/50/100).
- [x] MEPS ZIFM hyperparameter sweep (12 trials on gpu37).

## Refinement (2026-05-26)

- [x] Gate calibration (temperature + isotonic).
- [x] Large-K inference; resume train from `e120_tail20`.
- [x] Compare rank-1 vs rank-2; paper figures in `runs/figures/`.
- [x] Beat Tweedie RMSE via `meps_zifm_resume` (K=200 cal, RMSE **23563**).

## Optional follow-ups

- [ ] Per-unit zero metric: hierarchical gate or zero-only Bernoulli when ŷ>0.
- [ ] Ensemble `e120_tail20` (distribution) + `meps_zifm_resume` (RMSE).

## 2026-05-27 — TabCascade reproduction priority

Current priority: postpone additional MEPS-specific experiments and first reproduce a small subset of the official TabCascade experiments.

- [x] Clone and inspect the official TabCascade repository under `external/` (commit `28f5e0d`).
- [x] Run one smoke test on a small official dataset (`credit_g`, 500 steps, 14s, detection=0.0125).
- [x] Reproduce 2-3 official datasets:
  - [x] `nmes` — detection=0.314, train=496s (GMM encoder, 30k steps, gpu33 A100).
  - [x] `phoneme` — detection=0.735, train=462s.
  - [x] `credit_g` — detection=1.0† (suspicious; see LOG.md note), train=470s.
- [x] Record commands, configs, runtime, and metrics in `LOG.md` and `RESULTS.md`.

Decision target: determine whether TabCascade should be used as related work only, as a strong baseline, or as the backbone for a ZI-TabCascade / cascaded ZIFM method.

## Next steps (post-reproduction)

- [x] Decide on TabCascade role (interim): **strong baseline** pending MEPS Exp2/3.
- [x] **Exp1** TabCascade MEPS full-table (`run_meps_tabcascade_exp1.py`) — TOTEXP22 marginals + correlation.
- [x] **Exp2** TabCascade conditional Y|X vs ZIFM (same metrics; fair conditional protocol).
- [x] **Exp3** Zero-aware cascade ablation vs vanilla TabCascade.
- [ ] Optional: `adult` official dataset; credit_g detection postmortem.

**Gating (see `AGENT_NOTES.md`):** Exp2 TabCascade≥ZIFM → upgrade pressure; Exp3 ZI-cascade≫TabCascade → new backbone; else stay on ZIFM.

## True Conditional / Zero-Aware TabCascade (ZI-TabCascade)

- [x] Design conditional objective p(Y|X); X condition only, Y generated.
- [x] Data pipeline: ZIFM MEPS split (70/15/15, seed=42).
- [x] Phase A: MLP p(B|X) + CFM p(Z|X,B).
- [x] Stage 1a / 1b / 2 bins + train/eval scripts.
- [x] Eval: K-sample + `src/metrics/multi_sample.py`; KNN in `scripts/diagnostic/`.
- [x] Synthetic + MEPS runs on gpu37 (`runs/zi_tabcascade/`).
- [ ] Optional Phase B: conditional CatCDTD / HighResFlowModel hooks.
- [x] Multi-K eval (K=50/100/200) + bucket calibration report.
- [x] Shared MLP encoder + tail-aware CFM (code).
- [x] Wasserstein sweep on gpu37 (`s2_shared_mlp` best: pos.W 1157).
- [x] K=200 eval for dual_tail variants.
- [x] Hybrid mean head + mild coupling (`s2_dual_tail_hybrid`) — RMSE ok, Pos.W failed; tune blend down.
- [ ] Hybrid v2: mean_blend_common ≤0.08, mean_blend_tail=0, tail_shape_scale only on B=4.
- [x] 2-bin diagnostic (`meps_1b_2bin`) — Pos.W ~1903; bottleneck not bucket count alone.
- [x] **ZIFM positive-FM transplant** (`zifm_fm_2bin`, `zifm_fm_dualtail`) — 2bin Pos.W ~2519, dualtail ~1436 @ K=100; **not** ≈ ZIFM (~692); see `LOG.md`.
- [x] Gate/FM forced diagnostics (`diagnose_zi_tc_gate_fm.py`) — oracle gate, ZIFM gate, positive-only, transform audit; see `LOG.md`.
- [x] Training parity audit (`audit_zifm_fm_training_parity.py`) — see `LOG.md`; mismatch = init/epochs/joint lowres, not transforms.
- [x] ZIFM-FM control train (`zifm_fm_control_2bin`): velocity parity ~625 vs ZIFM ckpt ~754 on y>0.
- [x] ZIFM gate + control velocity eval — zero pooled ~0.011.
- [x] Tail calibration (`fit_zi_tc_tail_calibration.py`); val optimum inference_scale=2.0 (val tail q ~823).
- [ ] Dual-tail train/eval in flight (`queue_zi_tc_tail_dualtail_gpu37.sh`); test tail q still ~2.5k — monitor vs val.
- [ ] Optional: `zifm_gate` + **oracle bucket** on dual-tail for bucket-only ablation.
- [ ] (Later) Stage 3 FM variant, Stage 4 ablations, Stage 5 rich features.
# LOG

This file is append-only. Record setup actions, commands, experiment runs, issues, and result paths here.

> **Status snapshot (2026-05-26):** All planned gpu37 queues finished. Best MEPS model: `e120_tail20` (`tail_scale=2`). See [`STATUS.md`](STATUS.md) for run state, metrics summary, and artifact index.

## 2026-05-26 — Setup

- GPU policy: **SSH to gpu37** and run directly (`CUDA_VISIBLE_DEVICES` for idle GPU). No `srun`.
- Idle check: `ssh gpu37 nvidia-smi` — GPU0 busy (~100%), GPU1–2 idle at start.
- Conda env: `/shared/healthinfolab/phz24002/anaconda3/envs/zifm` (Python 3.10, torch 2.12+cu130).
- Project layout: `src/`, `scripts/`, `configs/`, `runs/`.

## 2026-05-26 — Synthetic experiments (gpu37 via SSH)

GPU check:

```bash
ssh gpu37 nvidia-smi
# GPU0 busy; GPU1–2 idle
```

Train ZIFM (GPU 1):

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/train.py \
  --config configs/synthetic_zifm.yaml'
```

Train vanilla CFM (GPU 2):

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=2 \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/train.py \
  --config configs/synthetic_vanilla_cfm.yaml'
```

Eval:

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/eval.py \
  --config configs/synthetic_zifm.yaml --run-dir runs/synthetic_zifm'
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=2 \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/eval.py \
  --config configs/synthetic_vanilla_cfm.yaml --run-dir runs/synthetic_vanilla_cfm'
```

Logs: `runs/train_zifm.log`, `runs/train_vanilla.log`. Metrics: `runs/synthetic_*/metrics.json`.

## 2026-05-26 — MEPS & data setup

- Data policy: `data/meps/` (HC-243 Stata PUF), `data/precip/` (daily temps + ZI rainfall proxy). See `data/README.md`.
- Download: `scripts/download_data.py` (AHRQ `h243dta.zip`).

MEPS baselines (login node CPU):

```bash
/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/run_meps_baselines.py
```

→ `runs/meps_baselines/baseline_metrics.json`, log `runs/meps_baselines.log`.

MEPS ZIFM train/eval (gpu37, GPU 1):

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/train.py --config configs/meps_zifm.yaml'
ssh gpu37 'cd ... && CUDA_VISIBLE_DEVICES=1 ... python scripts/eval.py --config configs/meps_zifm.yaml --run-dir runs/meps_zifm'
```

Note: added `log_positive: true` for MEPS CFM on positive expenditures (raw dollar scale unstable).

## 2026-05-26 — Multi-sample eval + ZIFM sweep

**Multi-sample** (`scripts/eval_meps_multisample.py`, K=20/50/100):

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/eval_meps_multisample.py \
  --config configs/meps_zifm.yaml --run-dir runs/meps_zifm --k-values 20 50 100'
```

**Sweep queue** (12 trials, train + eval + multi-sample each):

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  CUDA_VISIBLE_DEVICES=1 nohup bash scripts/queue_sweep_gpu37.sh > runs/queue_logs/nohup_sweep.out 2>&1 &'
```

Finished `2026-05-26T12:44:43-04:00`. Best trial: **e120_tail20** (`tail_scale=2`).  
Outputs: `runs/sweep_meps/sweep_summary.json`, `runs/sweep_meps/best_trial.json`, `configs/meps_zifm_best.yaml`.

New training knobs: `lambda_gate`, `lambda_cfm`, `tail_scale` in `src/zifm/flow.py`.

## 2026-05-26 — Refinement (calibration, large-K, resume, plots)

Pipeline: `scripts/run_meps_refinement.py` via `scripts/queue_refinement_gpu37.sh` on gpu37.

**Gate calibration** (`scripts/fit_gate_calibration.py`, `src/zifm/gate_calibration.py`):

- Fits temperature + isotonic on val split; saves `gate_calibration.json` + report.
- Chosen: **isotonic** (val Brier ≈ 0.099).

**Large-K eval** (`scripts/eval_meps_multisample.py --use-calibration`):

- `e120_tail20`: `multisample_large_k.json` (K=100,200,500), `multisample_cal_k.json`.

**Resume training** (`scripts/train_resume.py`, +80 epochs, lr=5e-4):

```bash
python scripts/train_resume.py --config configs/meps_zifm_resume.yaml \
  --init-run-dir runs/sweep_meps/e120_tail20 --extra-epochs 80
```

→ `runs/meps_zifm_resume/`. **K=200 calibrated mean RMSE 23563 < Tweedie 23610.**

**Trial comparison:** `runs/meps_trial_comparison.json` (`scripts/compare_meps_trials.py`).

**Figures:** `runs/figures/` (`scripts/plot_meps_results.py`).

## 2026-05-26 — gpu37 experiment queue (completed)

Launched on gpu37 GPU 1 (nohup, sequential):

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  CUDA_VISIBLE_DEVICES=1 nohup bash scripts/queue_gpu37.sh > runs/queue_logs/nohup.out 2>&1 &'
```

Queue PID on gpu37: **888007** (wrapper 888005). Finished `2026-05-26T03:55:53-04:00`.

Jobs in `scripts/queue_gpu37.sh`:

1. `precip_zifm.yaml` — train + eval
2. `precip_vanilla_cfm.yaml` — train + eval
3. `meps_vanilla_cfm.yaml` — train + eval + `prediction_metrics.json`
4. `meps_zifm` — `compare_meps_generative.py` on existing checkpoint

Monitor:

```bash
ssh gpu37 tail -f /shared/healthinfolab/phz24002/Zero-inflated-FM/runs/queue_logs/queue_main.log
```

Per-job logs: `runs/queue_logs/train_*.log`, `eval_*.log`, `pred_*.log`.

Outputs:

| Run | Metrics |
|-----|---------|
| `runs/precip_zifm/` | `metrics.json` |
| `runs/precip_vanilla_cfm/` | `metrics.json` |
| `runs/meps_vanilla_cfm/` | `metrics.json`, `prediction_metrics.json` |
| `runs/meps_zifm/` | `prediction_metrics.json` (added) |

## 2026-05-27 — TabCascade reproduction priority

Current priority: postpone additional MEPS-specific experiments and first reproduce a small subset of the official TabCascade experiments.

Recommended order:

1. Clone and inspect the official TabCascade repository under `external/`.
2. Run one smoke test on a small official dataset.
3. Reproduce 2-3 official datasets:
   - `nmes` first, because it is closest to healthcare expenditure;
   - `credit_g` or `phoneme` as a small classification dataset;
   - optionally `adult` if runtime is acceptable.
4. Record commands, configs, runtime, and metrics in `LOG.md` and `RESULTS.md`.
5. Do not adapt TabCascade to MEPS until the official reproduction behavior is understood.

Decision target: determine whether TabCascade should be used as related work only, as a strong baseline, or as the backbone for a ZI-TabCascade / cascaded ZIFM method.
## 2026-05-27 — TabCascade Official Reproduction (gpu33)

### Environment

- GPU: gpu33 A100-40GB PCIE (40960 MiB), completely idle.
- Python env: `/shared/healthinfolab/phz24002/anaconda3/envs/zifm` (Python 3.10, torch 2.12+cu130).
- Repo: `external/tabcascade` @ commit `28f5e0d`.
- Encoder: GMM (bypasses R/rpy2; `disttree/model.py` patched to make rpy2 import optional).
- Additional packages installed in `zifm` env: `omegaconf polars dython einops lightgbm torch-ema sdmetrics pyarrow`.

### Patches to external/tabcascade

1. `disttree/model.py`: wrapped `import rpy2` in try/except; `DistTree.__init__` raises `RuntimeError` with helpful message if `_HAS_RPY2=False`.
2. No other code changes — all TabCascade model code unmodified.

### Smoke test (credit_g, 500 steps)

```bash
ssh gpu33 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  CUDA_VISIBLE_DEVICES=0 nohup \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python \
  scripts/run_tabcascade.py --datasets credit_g --smoke \
  > runs/tabcascade/smoke_test.log 2>&1 &'
```

Result: detection=0.0125, total=14s. Pipeline confirmed end-to-end.

### Full reproduction run (nmes + credit_g + phoneme, 30k steps)

```bash
ssh gpu33 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  CUDA_VISIBLE_DEVICES=0 nohup \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python \
  scripts/run_tabcascade.py --datasets nmes credit_g phoneme \
  > runs/tabcascade/full_run.log 2>&1 &'
```

Finished sequentially on gpu33. Log: `runs/tabcascade/full_run.log`.

Results:

| Dataset | Detection score | Train (s) | Total (s) |
|---------|-----------------|-----------|-----------|
| nmes    | **0.3140** | 496 | 534 |
| credit_g | 1.0000† | 470 | 471 |
| phoneme | **0.7349** | 462 | 471 |

†`credit_g` eval time was 0.06s (vs 37s for nmes), indicating the 5-fold LightGBM detection eval may have collapsed. The detection score of 1.0 is a known edge case with small tabular datasets.

Results JSON: `runs/tabcascade/{nmes,credit_g,phoneme}/results.json`, `runs/tabcascade/summary.json`.
Full results table: `RESULTS.md`.

### Config used (from model/config.yaml, encoder overridden to gmm)

```yaml
data:
  encoder: gmm  # overridden from dt
  max_depth: 8
  k_max: 10
  batch_size: 4096
lowres:
  training:
    num_steps_train: 30000
    lr: 0.001
    ema_decay: 0.999
    scheduler: true
    patience: 10
highres:
  model:
    generation_steps: 200
```

### NMES re-run with official DT encoder (2026-05-27, gpu33)

Env: `anaconda3/envs/tabcascade` (R at `envs/tabcascade/bin/R`, DistTree OK).

```bash
ssh gpu33 'source .../conda.sh && conda activate .../envs/tabcascade && \
  export CUDA_VISIBLE_DEVICES=0 && cd .../Zero-inflated-FM && \
  nohup .../envs/tabcascade/bin/python scripts/run_tabcascade_repro.py \
    --dataset nmes --encoder dt --missing-mechanism none \
    --out-dir runs/tabcascade/nmes_dt \
    > runs/tabcascade/logs/nmes_dt.log 2>&1 &'
```

**Result:** detection_score = **0.9967** (paper reports ~0.982 for nmes). Train 518s, eval 23s, total 542s.

Compare to GMM encoder same setup: detection = 0.314 (not comparable to paper).

Fix: `run_tabcascade_repro.py` now `mkdir -p` before `--save-model`.

### NMES full metrics (DT encoder, 2026-05-27)

```bash
python scripts/eval_tabcascade_metrics.py --dataset nmes --encoder dt \
  --out-dir runs/tabcascade/nmes_dt --metrics-only
```

Output: `runs/tabcascade/nmes_dt/metrics_full.json` (detection 0.999, alpha_precision 0.979, MLE |diff| 0.060 on test, etc.).

### Detection on TEST split (2026-05-27)

User correction: primary detection should use held-out **test** (not train as in toy_example).

```bash
python scripts/eval_detection_test_only.py --dataset nmes --out-dir runs/tabcascade/nmes_dt
```

NMES (DT, test_prop=0.2): **detection_score=0.888** on test (n=882); train-side (toy_example style)=0.998.

Paper ~0.982 likely matches train-split protocol (official notebook uses `df_trn`).

## 2026-05-27 — Additional official DT runs (phoneme, credit_g)

Parallel launch:

```bash
# gpu33
python scripts/run_tabcascade_repro.py --dataset phoneme --encoder dt --missing-mechanism none \
  --out-dir runs/tabcascade/phoneme_dt --save-model

# gpu37
python scripts/run_tabcascade_repro.py --dataset credit_g --encoder dt --missing-mechanism none \
  --out-dir runs/tabcascade/credit_g_dt --save-model
```

Results (`detection_split=test`):
- `phoneme_dt`: detection=0.8885, train=476s, total=480.5s, n_test=1081.
- `credit_g_dt`: detection=0.7058, train=477s, total=478.8s, n_test=200.

JSON artifacts:
- `runs/tabcascade/phoneme_dt/metrics.json`
- `runs/tabcascade/credit_g_dt/metrics.json`

### 2026-05-27 — Train-side detection backfill (DT)

Using existing checkpoints (`scripts/eval_detection_test_only.py`) to compute both test and train-style detection:

- nmes: test=0.8883, train=0.9985
- phoneme: test=0.8885, train=1.0000
- credit_g: test=0.7057, train=0.9692

Outputs:
- `runs/tabcascade/nmes_dt/detection_test.json`
- `runs/tabcascade/phoneme_dt/detection_test.json`
- `runs/tabcascade/credit_g_dt/detection_test.json`

## 2026-05-28 — MEPS Exp1 TabCascade full-table (started)

Gating tree written to `AGENT_NOTES.md`; TODO updated.

Data: `scripts/prepare_meps_tabcascade_data.py` → `external/tabcascade/data/raw/meps/meps.csv` (n=22431, zero_rate≈0.151).

Smoke (500 steps, gpu33): pipeline OK; `runs/tabcascade/meps_dt/exp1_full_table.json` (underfit as expected).

Full run launched on gpu33:

```bash
nohup .../envs/tabcascade/bin/python scripts/run_meps_tabcascade_exp1.py \
  --encoder dt --num-steps 30000 \
  > runs/tabcascade/logs/meps_exp1_full.log 2>&1 &
```

Output target: `runs/tabcascade/meps_dt/exp1_full_table.json`

## 2026-05-28 — MEPS Exp2 TabCascade conditional Y|X (completed)

Implemented script: `scripts/run_meps_tabcascade_exp2.py`.

Protocol:
- Load TabCascade DT checkpoint from Exp1 (`runs/tabcascade/meps_dt/checkpoint/`).
- Generate synthetic joint pool (`exp2_joint_pool.parquet`).
- Build approximate conditional `Y|X` sampler via nearest-neighbor resampling in X-space.
- Evaluate with `src/metrics/multi_sample.py` (same metric function as ZIFM multisample eval).

Launch (gpu33):

```bash
ssh gpu33 'source /shared/healthinfolab/phz24002/anaconda3/etc/profile.d/conda.sh && \
  conda activate /shared/healthinfolab/phz24002/anaconda3/envs/tabcascade && \
  export CUDA_VISIBLE_DEVICES=0 && cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  /shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin/python scripts/run_meps_tabcascade_exp2.py \
    --encoder dt --num-steps 30000 --skip-train --k-values 50 100 200 \
    --pool-multiplier 6 --neighbor-candidates 256 --temperature 0.1 \
    --out-dir runs/tabcascade/meps_dt'
```

Outputs:
- `runs/tabcascade/meps_dt/exp2_conditional_metrics.json`
- `runs/tabcascade/meps_dt/exp2_joint_pool.parquet`
- `runs/tabcascade/logs/meps_exp2_conditional.log`

Key metrics:
- K=100: mean RMSE **26233**, zero_mass_error_pooled **0.01197**, positive Wasserstein **847.8**, positive tail q error **3263.1**
- K=200: mean RMSE **26289**, zero_mass_error_pooled **0.01192**, positive Wasserstein **857.5**, positive tail q error **3107.8**

## 2026-05-28 — MEPS Exp3 zero-aware cascade ablation (completed)

Implemented script: `scripts/run_meps_tabcascade_exp3.py`.

Ablation design:
- `vanilla`: same Exp2 conditional protocol (KNN resampling from TabCascade synthetic joint pool).
- `zero_aware`: fit real-train gate `p0(X)` (logistic regression), sample zero/nonzero by gate, then sample positive values from positive-only neighbors.

Launch (gpu33):

```bash
ssh gpu33 'source /shared/healthinfolab/phz24002/anaconda3/etc/profile.d/conda.sh && \
  conda activate /shared/healthinfolab/phz24002/anaconda3/envs/tabcascade && \
  export CUDA_VISIBLE_DEVICES=0 && cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  /shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin/python scripts/run_meps_tabcascade_exp3.py \
    --encoder dt --num-steps 30000 --skip-train --k-values 50 100 200 \
    --pool-multiplier 6 --neighbor-candidates 256 --temperature 0.1 \
    --out-dir runs/tabcascade/meps_dt'
```

Outputs:
- `runs/tabcascade/meps_dt/exp3_ablation_metrics.json`
- `runs/tabcascade/meps_dt/exp3_joint_pool.parquet`
- `runs/tabcascade/logs/meps_exp3_ablation.log`

Selected results:
- K=100 vanilla: RMSE **26258**, pooled zero err **0.01182**, pos W **850.1**, tail **3221.4**
- K=100 zero-aware: RMSE **26100**, pooled zero err **0.00379**, pos W **865.2**, tail **3077.1**
- K=200 vanilla: RMSE **26177**, pooled zero err **0.01226**, pos W **846.4**, tail **3138.4**
- K=200 zero-aware: RMSE **26196**, pooled zero err **0.00377**, pos W **825.3**, tail **2297.8**

## 2026-06-01 — ZI-TabCascade implementation + gpu37 queue

Code: `src/zi_tabcascade/` (`bins.py`, `condition_encoder.py`, `lowres_mlp.py`, `highres_cfm.py`, `model.py`), configs `configs/zi_tc_*.yaml`, `scripts/train_zi_tabcascade.py`, `scripts/eval_zi_tabcascade.py`, `scripts/plot_zi_tabcascade.py`.

KNN diagnostic relocated: `scripts/diagnostic/meps_tabcascade_knn_proxy.py`; `run_meps_tabcascade_exp2.py` is a thin wrapper.

gpu37 queue (GPU 1):

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  nohup bash scripts/queue_zi_tabcascade_gpu37.sh > runs/queue_logs/zi_tabcascade_queue.log 2>&1 &'
```

Trained + evaluated: synthetic + MEPS stages 1a, 1b, 2. Log: `runs/queue_logs/zi_tabcascade_queue.log`. Metrics: `runs/zi_tabcascade/*/multisample_metrics.json`. Figures: `runs/figures/zi_tabcascade/`.

MEPS K=50 summary: 1a RMSE 23715 / pos.W 2200; 1b RMSE 23648 / pos.W 1875; 2 RMSE 23666 / pos.W 1358 / zero_pool 0.0042. Stage 1 pos.-Wass. gate not met; Stage 2 zero gate met for 2 (and 1a).

## 2026-06-02 — ZI-TabCascade Wasserstein improvement sweep

Code: shared encoder (`src/zi_tabcascade/encoders.py`), tail-aware CFM, multi-K eval, bucket diagnostics, sweep configs.

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  nohup bash scripts/queue_zi_tc_wass_sweep_gpu37.sh > runs/queue_logs/zi_tc_wass_sweep.log 2>&1 &'
# tail recipe failed mid-sweep; fixed replay bug; resumed:
bash scripts/queue_zi_tc_wass_resume_gpu37.sh
```

Best result: **s2_shared_mlp** K=100 RMSE 23598, pos.W **1157**, zero_pool 0.0019. Full tail recipe degraded metrics. Comparison: `runs/zi_tabcascade/sweep_comparison.json`. **Mainline gate not met** — ZIFM resume pos.W ~692 @ K=100.

## 2026-06-02 — ZI-TabCascade light sweep (dual tail head)

Code: dual high-res head (`head_common` B=1–3, `head_tail` B=4), light bucket weights, bucket freq calibration loss, K=100 eval protocol, `compare_zi_tc_k100.py`.

```bash
ssh gpu37 'cd ... && CUDA_VISIBLE_DEVICES=1 nohup bash scripts/queue_zi_tc_light_gpu37.sh > runs/queue_logs/zi_tc_light_sweep.log 2>&1 &'
```

Best @ K=100: **s2_dual_tail** pos.W **952.7**, RMSE 23861, tail_q 1562, zero_pool 0.0011. Light bucket weights alone hurt (pos.W 2003). Table: `runs/zi_tabcascade/k100_comparison.json`.

## 2026-06-02 — Dual-tail K=200 + hybrid mean calibration

```bash
ssh gpu37 'cd ... && CUDA_VISIBLE_DEVICES=1 nohup bash scripts/queue_zi_tc_dual_next_gpu37.sh > runs/queue_logs/zi_tc_dual_next.log 2>&1 &'
```

- K=200 **s2_dual_tail**: Pos.W **975.5**, RMSE 23743 (stable vs K~100).
- **s2_dual_tail_hybrid**: RMSE **23607** @ K=100 but Pos.W **2065** — mean blend too aggressive for distribution.
- Tables: `k100_comparison.json`, `k200_comparison.json`.

## 2026-06-02 — Residual ZI-TabCascade (ZIFM shortcut)

Implemented residual stack:
- `src/zifm/frozen_sampler.py` (load/freeze `meps_zifm_resume` gate + velocity + calibration)
- `DeltaHighResCFM` in `src/zi_tabcascade/highres_cfm.py`
- `src/zi_tabcascade/residual_model.py`
- scripts: `train_zi_tabcascade_residual.py`, `eval_zi_tabcascade_residual.py`, `queue_zi_tc_residual_gpu37.sh`

Run:

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  nohup bash scripts/queue_zi_tc_residual_gpu37.sh > runs/queue_logs/zi_tc_residual.log 2>&1 &'
```

Results:
- Variant A (`residual_meps`): K=100 RMSE 23724, pooled zero 0.0992, Pos.W 3157
- Variant B blend (best alpha from grid): K=100 RMSE 23658, pooled zero 0.0778, Pos.W 2327
- Both residual variants are significantly worse than `s2_dual_tail` and ZIFM on distribution/zero metrics.

Artifacts:
- `runs/zi_tabcascade/residual_meps/residual_eval_blend.json`
- `runs/zi_tabcascade/residual_meps/residual_eval_residual.json`
- `runs/zi_tabcascade/k100_comparison.json`, `runs/zi_tabcascade/k200_comparison.json`

## 2026-06-02 — 2-bin ZI-TabCascade diagnostic (stage=1b, n_positive_bins=1)

Purpose: isolate whether bottleneck comes from bucket design vs high-resolution FM/diffusion implementation.

Config:
- `configs/zi_tc_meps_1b_2bin.yaml`
- `stage: 1b`
- `n_positive_bins: 1` (effectively zero bucket + one positive bucket)

Run:

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 \
  /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/train_zi_tabcascade.py \
  --config configs/zi_tc_meps_1b_2bin.yaml && \
  CUDA_VISIBLE_DEVICES=1 /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python \
  scripts/eval_zi_tabcascade.py --config configs/zi_tc_meps_1b_2bin.yaml --k-values 100 200'
```

Results (`runs/zi_tabcascade/meps_1b_2bin/metrics_k*.json`):
- K=100: RMSE **24170.9**, MAE 9170.6, pooled zero err **0.0166**, subgroup zero err **0.0165**, Pos.W **1903.3**, tail q err **5797.6**
- K=200: RMSE **24336.3**, MAE 9219.2, pooled zero err **0.0166**, subgroup zero err **0.0165**, Pos.W **2035.5**, tail q err **5982.8**

Comparison references:
- `s2_dual_tail` K=100: Pos.W ~1013, tail q ~1730
- `meps_zifm_resume` K=100: Pos.W ~692, tail q ~1033

Conclusion:
- 2-bin/coarse bucketing is clearly worse on distribution and zero calibration.
- This supports that the main bottleneck is not just bucket semantics; high-resolution generator quality remains a key limiter.

## 2026-06-02 — ZIFM positive-FM transplant (diagnostic)

Purpose: isolate FM/generator/training vs cascade bucket design by swapping high-res `HighResCFM` for ZIFM-identical positive FM (`VelocityMLP`, `cfm_loss`, `integrate_velocity`, `log1p(y/2)`, Euler 50 steps).

Code: `src/zi_tabcascade/zifm_positive_fm.py`; `ConditionalCascade` flag `highres_backend: zifm`.

Configs:
- `configs/zi_tc_zifm_fm_2bin.yaml` → `runs/zi_tabcascade/zifm_fm_2bin` (stage 1b, 2 bins, cond=X only)
- `configs/zi_tc_zifm_fm_dualtail.yaml` → `runs/zi_tabcascade/zifm_fm_dualtail` (stage 2, 4 pos bins, cond=X only)

Queue:

```bash
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  nohup bash scripts/queue_zi_tc_zifm_fm_gpu37.sh > runs/queue_logs/zi_tc_zifm_fm_all.log 2>&1 &'
```

Interpretation (pre-registered):
- **ZIFM-FM-2bin ≈ ZIFM** → bottleneck in legacy `HighResCFM` / ZI-TC training or eval aggregation, not bucket count.
- **ZIFM-FM-2bin still off** → check low-res gate `p(B|X)`, K-sample aggregation, eval protocol.
- **ZIFM-FM-dualtail > s2_dual_tail** → dual-tail buckets help once FM matches ZIFM.

Results (gpu37, 2026-06-02):

| Model | K | RMSE | Zero pooled | Pos.W | Tail q err |
|-------|---|------|-------------|-------|------------|
| ZIFM resume (cal) | 100 | 23731 | 0.0109 | **692** | 1033 |
| ZIFM-FM-2bin | 100 | 23699 | 0.0183 | 2519 | 13633 |
| ZIFM-FM-2bin | 200 | 23678 | 0.0181 | 2569 | 13628 |
| meps_1b_2bin (CFM) | 100 | 24171 | 0.0166 | 1903 | 5798 |
| ZIFM-FM-dualtail | 100 | 23912 | 0.0074 | 1436 | 8609 |
| s2_dual_tail (CFM) | 100 | 24069 | 0.0005 | **1013** | 1731 |

Conclusion (transplant diagnostic):
- **ZIFM-FM-2bin does not approach ZIFM** on positive Wasserstein (~4× worse) despite identical high-res FM stack (`cfm_loss`, `VelocityMLP(256)`, log1p/2, Euler-50). RMSE is similar (~23700).
- Bottleneck is **not** “HighResCFM architecture alone” in isolation — replacing it with ZIFM FM inside a cascade still fails distribution match.
- Next checks: **low-res `p(B|X)` vs ZIFM gate** (cascade zeros via `B=0` sample, not Bernoulli gate); **K-draw aggregation**; optional ablation: ZIFM gate + ZIFM velocity end-to-end inside eval script.
- **ZIFM-FM-dualtail** improves over 2-bin FM transplant (1436 vs 2519 Pos.W) but **does not beat** `s2_dual_tail` CFM (1013) or ZIFM — dual-tail buckets are not yet an enhancement once FM matches ZIFM.

## 2026-06-02 — Gate / positive-FM forced diagnostics

Script: `scripts/diagnose_zi_tc_gate_fm.py` (`src/zi_tabcascade/gate_fm_diag.py`).

Modes @ K=100: `cascade_lowres`, `oracle_gate` (true Y>0), `zifm_gate`, `positive_only`, `zifm_baseline`; plus transform audit and `transplant_pos_wass` vs `zifm_checkpoint_pos_wass` on y>0 units (no zero mix).

**ZIFM-FM-2bin** (`runs/zi_tabcascade/zifm_fm_2bin/gate_fm_diag_k100.json`):

| Mode | Pos.W (full) | Pos.W (y>0 subset) | zero_pool |
|------|--------------|-------------------|-----------|
| cascade_lowres | 2537 | 2228 | 0.018 |
| oracle_gate | **2555** | 2555 | ~0 |
| zifm_gate | 2600 | 2292 | 0.011 |
| zifm_baseline | **705** | 1072 | 0.011 |

- Transform audit: `forward/inverse max diff = 0` (log1p/2 matches ZIFM).
- **Oracle gate does not fix Pos.W** → not only low-res mixing; **cascade-trained velocity ≠ ZIFM checkpoint velocity** (`transplant_pos_wass` ~2542 vs `zifm_checkpoint_pos_wass` ~715 on y>0 units).

**ZIFM-FM-dualtail** (`gate_fm_diag_k100.json`):

| Mode | Pos.W (full) | Pos.W (y>0 subset) |
|------|--------------|-------------------|
| cascade_lowres | 1482 | 1926 |
| oracle_gate | **1358** | 1358 |
| zifm_gate | 1375 | 1803 |
| zifm_baseline | **670** | 974 |

- Oracle helps dual-tail vs cascade lowres (1482→1358) but still far from ZIFM (~670).
- Transplant velocity on y>0: Pos.W ~1405 vs ZIFM ckpt ~711.

**Conclusion:** Hidden transform mismatch ruled out. Failures split into (1) **gate / bucket sampling** (2bin oracle≈cascade; dual-tail oracle modest gain) and (2) **FM weights trained inside cascade** do not match standalone ZIFM FM even under identical architecture/loss.

## 2026-06-02 — Training parity audit (why cascade FM weights ≠ ZIFM checkpoint)

Script: `scripts/audit_zifm_fm_training_parity.py` → `runs/zi_tabcascade/*/training_parity_audit.json`.

**Ruled out:** FM `X` = raw sklearn-scaled features (not encoder `h`); identical `cfm_loss` (t, noise, log1p(y/2), MSE mean); `y` shape; batch 512; hidden 256; `b>0` ≡ `y>0` on train set; cascade `_highres_loss` vs direct `cfm_loss` **abs_diff=0** on fixed batch.

**Root causes (ranked):**

1. **Init:** cascade velocity random; ZIFM checkpoint = `e120_tail20` sweep + 80-epoch resume.
2. **Epochs:** cascade 120 joint vs ~200 ZIFM velocity steps.
3. **Joint objective:** `λ_low·CE(lowres)` + `λ_high·cfm` one backward (velocity grad isolated, but trajectory differs from gate→cfm sequential training).

**Not causes:** bucket conditioning (`x_only`), transform/normalization, positive filter semantics, weight decay.

End-epoch `high`/`cfm` both ~2.47 but different weights → similar loss, different generators (gate diag: transplant Pos.W ~2.5k vs ZIFM ckpt ~715 on y>0).

**Controls:** init velocity from `meps_zifm_resume`; velocity-only optimizer; match 200 epochs.

## 2026-06-02 — ZIFM-FM parity control (queued)

Config: `configs/zi_tc_zifm_fm_control_2bin.yaml` → `runs/zi_tabcascade/zifm_fm_control_2bin`

- `velocity_init_checkpoint: runs/meps_zifm_resume/checkpoint.pt`
- `velocity_only: true` (y>0 CFM only, dedicated Adam on velocity)
- `epochs: 200`, `velocity_lr: 0.0005`, `lambda_low: 0`

Queue: `bash scripts/queue_zi_tc_zifm_fm_control_gpu37.sh` (train + eval + gate diag).

Pass criterion: gate diag `transplant_pos_wass` ≈ `zifm_checkpoint_pos_wass` (~715); then re-introduce dual-tail.

## 2026-06-02 — ZIFM gate + recovered velocity (mainline sampling path)

**Policy:** keep `configs/zi_tc_velocity_recipe.yaml`; **do not use cascade low-res gate** for inference.

**Sampling:** `sample_gate: zifm` in `scripts/eval_zi_tabcascade.py` + `src/zi_tabcascade/zifm_gated_sample.py`  
→ frozen ZIFM gate (`meps_zifm_resume` + calibration) + positive FM from `zifm_fm_control_2bin` velocity.

Eval config: `configs/zi_tc_zifm_gate_control.yaml` → `runs/zi_tabcascade/zifm_gate_control_2bin/`

Results @ K=100:
- RMSE **23663**, MAE 9193
- **zero pooled 0.0108** (ZIFM ref ~0.0109) — **zero cal passed**
- Pos.W **646** (ZIFM ~692)
- tail q ~2703

**Next:** `configs/zi_tc_zifm_fm_dualtail_gate.yaml` (stage 2 buckets + same gate/recipe) after confirming tail q tuning.

## 2026-06-03 — Tail calibration + dual-tail pipeline

**Tail tune** (`scripts/fit_zi_tc_tail_calibration.py`, val K=50): sharp optimum at **inference_tail_scale=2.0** (val tail q **~823**); off-scale (e.g. 1.75/2.25) degrades badly. Optional **positive_multiplier=1.04**.

**Pipeline** (`queue_zi_tc_tail_dualtail_gpu37.sh`): tune → gated 2bin eval w/ `tail_calibration.json` → train `zifm_fm_dualtail_gate` (200ep) → eval `zifm_gate_dualtail_eval`.

Artifacts: `runs/zi_tabcascade/zifm_gate_control_2bin/tail_calibration.json`

## 2026-06-03 — ZIFM network architecture ablation (gpu37)

**Code:** `src/zifm/nets.py` (`baseline|enc|deep|dual`), `layers` on `VelocityMLP`/`ZeroGateMLP`; `scripts/train.py` + `load_zifm_from_checkpoint` in eval/frozen sampler. Enc arch: gate head vs encoder+velocity head **split optimizers** (encoder not stepped between gate/CFM backward).

**Configs:** `configs/zifm_arch/{enc,deep,dual}_meps.yaml` → `runs/zifm_arch/`.

**Queue:** `scripts/queue_zifm_arch_gpu37.sh`; resume after gate-cal yaml fix: `scripts/resume_zifm_arch_gpu37.sh`. Logs: `runs/queue_logs/zifm_arch*.log`.

**Train:** enc + deep @ 120 ep, GPU1. **Eval:** gate isotonic + K=100/200 (`multisample_by_k.json`, `multisample_cal_by_k.json`).

**K=200 cal RMSE (primary):** resume **23563** &gt; deep **23748** &gt; enc **23769**. Zero pooled all ~0.012 (&lt; 0.015). Pos.W/tail q much worse on enc/deep.

**Compare:** `python scripts/compare_zifm_arch.py --k 200 --calibrated` → `runs/zifm_arch/comparison_k200_cal.json`.

**Decision:** skip V3 `dual_meps` for now; keep `meps_zifm_resume` mainline; no cascade dual-tail merge until native ZIFM RMSE wins.

## 2026-06-03 — Log-standardized target + SDPM target-space refinement

**Policy:** 不做架构放大；主分支改为 **logstd ZIFM**（`z_raw=log1p(y/2)`，训练集正部拟合 `z=(z_raw-μ)/σ`）。对照 `meps_zifm_resume` 仍用原 log 无标准化。

**Active branch:** `configs/meps_zifm_active.yaml` → `configs/meps_zifm_logstd.yaml` → `runs/meps_zifm_logstd/`

**Transform 拟合（MEPS train Y>0）：** `μ≈7.04`, `σ≈1.75`, `tail_scale=2` → `runs/meps_zifm_logstd/log_transform.json`

**Baseline logstd 训练：** 120 ep, `lr=1e-3`, gate isotonic → test K=200 cal RMSE **23608**, Pos.W **431**, tail q **1906**（`multisample_cal_by_k.json`）

### SDPM 后验 target 精炼（gpu37）

**代码：** `src/zifm/target_refinement.py`；`scripts/fit_zifm_target_refinement.py`（val K=50 采样拟合）；`scripts/eval_meps_multisample_refined.py`（test）；`scripts/report_logstd_refinement.py`

**队列：** `scripts/queue_logstd_sdpm_gpu37.sh` → 中断后 `scripts/resume_logstd_sdpm_gpu37.sh`；日志 `runs/queue_logs/logstd_sdpm_resume.log`

**三种精炼（均在标准化 z 空间，仅改 Y>0 样本）：**

1. **affine:** `z' = a*z + b`（val 网格搜索，zero pooled ≤ 0.015）
2. **piecewise_affine:** 断点 = val 正部 z 的 q80/q95；三段逐段矩匹配求 `(a_i,b_i)`
3. **quantile_match:** q50/q90/q95/q99 分位数映射（`np.interp`）

**Test + gate cal（节选）：**

| 方法 | K | RMSE | MAE | zero | Pos.W | tail q |
|------|---|------|-----|------|-------|--------|
| logstd baseline | 200 | 23608 | 9016 | 0.0107 | 431 | 1906 |
| + affine | 200 | 23685 | 9016 | 0.0102 | **355** | 2370 |
| + quantile_match | 200 | **23597** | **8982** | 0.0103 | 1761 | 2487 |
| meps_zifm_resume (ref) | 200 | **23563** | — | 0.0112 | 696 | 1112 |

**结论（RMSE 优先）：** `quantile_match` 略优于未精炼 logstd，仍略逊于 resume；`affine` 换更好 Pos.W。精炼参数见 `runs/meps_zifm_logstd/refinement/target_refinement_*.json`。

### tail_scale 网格（120 ep + log_standardize + K=100 cal）

`runs/meps_zifm_logstd_ts{1p0,1p5,2p0,2p5,3p0}/`（2.0 复用 `meps_zifm_logstd`）

| tail_scale | RMSE | zero | Pos.W | tail q |
|------------|------|------|-------|--------|
| 1.0 | 23706 | 0.0109 | 496 | 2363 |
| 1.5 | 23690 | 0.0107 | 452 | 2276 |
| **2.0** | 23711 | 0.0109 | **428** | **1990** |
| 2.5 | 23749 | 0.0093 | 525 | 2557 |
| 3.0 | 23681 | 0.0101 | 501 | 2086 |

训练尺度 **2.0** 在分布指标上仍最均衡；单靠改 scale 未明显压低 RMSE。

### K / NFE 扫描（logstd + quantile_match 精炼，test）

`scripts/sweep_logstd_k_nfe.py` → `runs/meps_zifm_logstd/refinement/k_nfe_sweep.json`

| 配置 | RMSE | MAE | zero | Pos.W | tail q |
|------|------|-----|------|-------|--------|
| K=500, steps=20 | **23550** | 8760 | 0.0102 | 1860 | 1755 |
| K=1000, steps=20 | 23556 | 8772 | 0.0102 | 1877 | 2029 |
| K=1000, steps=100 | 23546 | 9078 | 0.0103 | 1937 | 3247 |

**经验：** 增大 K、减少 ODE 步（20）有利于 RMSE；steps=100 恶化 tail q。

### SDPM 连续零 latent（ablation only）

`scripts/ablate_sdpm_zero_latent.py` → `refinement/sdpm_zero_ablation.json`

- Bernoulli: Brier 0.0995, zero pooled 0.0011
- Continuous soft gate: Brier 相同，**zero pooled 0.14** → **不替换 Bernoulli gate**

### 工作流命令备忘

```bash
# 精炼拟合 + test eval
python scripts/fit_zifm_target_refinement.py --config configs/meps_zifm_logstd.yaml
python scripts/eval_meps_multisample_refined.py --config configs/meps_zifm_logstd.yaml \
  --run-dir runs/meps_zifm_logstd --k-values 100 200 --use-calibration \
  --target-refinement runs/meps_zifm_logstd/refinement/target_refinement_quantile_match.json

# K/NFE
python scripts/sweep_logstd_k_nfe.py --config configs/meps_zifm_logstd.yaml \
  --target-refinement runs/meps_zifm_logstd/refinement/target_refinement_quantile_match.json
```

**下一步：** logstd + `quantile_match` + K≥500、steps=20；若要 Pos.W 接近 resume 可试 `affine` 精炼；resume 80 ep @ 5e-4 仍在 logstd 上做公平对比。

## 2026-06-03 — 三条高风险 ZIFM 分支（不做架构放大 / 不做 TabCascade dual-tail）

**主分支仍为** `runs/meps_zifm_logstd`。新实验在 `runs/branches/`。汇总：`python scripts/report_zifm_branches.py`。

| 分支 | 代码 | 训练 | 运行目录 |
|------|------|------|----------|
| 1. Conditional residual | `src/zifm/cond_residual.py` | `train_cond_residual_zifm.py`（moment 20ep + FM 120ep） | `runs/branches/cond_residual_meps/` |
| 2. Body-tail mixture | `src/zifm/body_tail.py` | `train_body_tail_zifm.py`（frozen logstd + tail head + val 校准） | `runs/branches/body_tail_meps/`, `body_tail_q95_meps/` |
| 3. Dist FT | `src/zifm/dist_finetune.py` | `finetune_dist_zifm.py`（logstd init, gate 冻结, 40ep） | `runs/branches/dist_ft_meps/` |

**队列（gpu37）：** `queue_zifm_branches_gpu37.sh` 完成 branch1 后 body_tail 在 `calibrate_body_tail` 因 `requires_grad` 中断 → 修 `body_tail.py`（`.detach()`）→ `resume_zifm_branches_gpu37.sh` **已全部跑完**（`zifm_branches_resume.log`）。

**Eval：** `eval_zifm_branches.py` — test, gate cal（cond_residual / dist_ft）, K∈{100,200,500}, steps∈{20,50}；指标含 **pos_q90/q95/q99_err**（`src/metrics/branch_metrics.py`）。

### Test 结果摘要（对照：logstd K=200 steps=50 RMSE≈23608；resume K=200 cal **23563**）

| 分支 | 配置 | RMSE | MAE | zero | Pos.W | tail q | q90 err | q95 err | q99 err |
|------|------|------|-----|------|-------|--------|---------|---------|---------|
| **cond_residual** | K=200, steps=50 | **23528** | 8767 | 0.0104 | **630** | 2140 | 1203 | 3852 | 1365 |
| cond_residual | K=500, steps=50 | 23543 | 8751 | 0.0103 | 612 | **1921** | 1124 | 3691 | **949** |
| cond_residual | K=200, steps=20 | 23578 | 8487 | 0.0103 | 1280 | 7185 | 2732 | 7050 | 11773 |
| dist_ft | K=200, steps=20 | 23702 | 9048 | 0.0105 | **434** | **1189** | 1060 | 697 | 1811 |
| dist_ft | K=500, steps=20 | 23586 | 8966 | 0.0100 | 437 | 1093 | 1124 | 606 | 1547 |
| dist_ft | K=500, steps=50 | 23620 | 9369 | 0.0099 | 1009 | 6643 | 2909 | 3196 | 13823 |
| body_tail q90 | K=200, steps=20 | 23671 | 9342 | 0.0104 | 1393 | 4027 | 5785 | 2259 | 4036 |
| body_tail q95 | K=200, steps=20 | 23645 | 9295 | 0.0102 | 1183 | 4604 | 4214 | 5990 | 3609 |

**结论（2026-06-03）：**

- **RMSE：** `cond_residual` @ K=200 steps=50（**23528**）为三分支最佳，略优于 logstd、仍差 resume ~35 点；**steps=20 对 cond_residual 有害**（tail/Pos.W 崩）。
- **Pos.W：** `dist_ft` steps=20 最接近 logstd（~434）；cond_residual steps=50 次之（~630）。
- **Tail q：** `dist_ft` steps=20 最好（~1189），但仍差于 resume（~1112）；body-tail **未达标**。
- **Body-tail：** q90/q95 均未带来 RMSE/tail 增益，暂不继续。
- **Dist FT：** val 多目标选 best ep=5（composite≈11553）；test RMSE 未超 cond_residual；tail/Pos.W 在 steps=20 尚可。
- **TabCascade dual-tail / 架构放大：** 明确不做。

**产物：** 各 run 下 `branch_eval_test.json`；dist_ft 另存 `best_val_metrics.json`、`dist_ft_config.json`。

```bash
python scripts/report_zifm_branches.py
```

### cond_residual 下一步（2026-06-03，gpu37 排队中）

**优先分支：** `runs/branches/cond_residual_meps` → tail FT → `runs/branches/cond_residual_tail_ft`

| 任务 | 脚本 | 说明 |
|------|------|------|
| K×steps 扫描 | `sweep_cond_residual_eval.py` | K∈{200,500,1000}, steps∈{40,50,60} → `sweep_k_steps.json` |
| Tail-weighted FT | `finetune_cond_residual_tail.py` | gate 冻结；CFM 对 residual 上分位加权；val 多目标选模 |
| 推理 r tail scale | `calibrate_inference_r_tail_scale` | val 网格 `inference_r_tail_scale`（类似 inference tail scale） |

**队列：** `bash scripts/queue_cond_residual_next_gpu37.sh` → `runs/queue_logs/cond_residual_next.log`

**body-tail：** `.detach()` 已修；`body_tail` / `dist_ft` 已在 `zifm_branches_resume` 跑完。

**汇总：** `python scripts/report_cond_residual_sweeps.py`

## 2026-06-04 — 最终候选表 + conservative hybrid（cond_residual ⊗ dist_ft）

**混合方式：** `draw_split` — 共享 cond gate 的 Bernoulli 零掩码；正部样本中最后 `round(w·K)` 条用 `dist_ft` FM 轨迹，其余用 `cond_residual`（cond steps=50, dist steps=20）。

**Validation 选权：** `max_w_dist=0.4` → `hybrid_calibration.json` → **w_dist=0.40**（`feasible_rmse_min_tail`，val 网格内 tail 最优且 RMSE≤cond·1.01）。

**Test 诊断扫权：** `scripts/sweep_hybrid_test_weights.py` → `test_w_sweep.json`（同缓存、17 个 w）。

| 配置 | RMSE | Pos.W | tail q | 备注 |
|------|------|-------|--------|------|
| cond_residual K200 s50 | **23528** | 630 | 2140 | RMSE 标杆 |
| dist_ft K200 s20 | 23702 | **434** | **1189** | tail/Pos.W 标杆 |
| **hybrid val w=0.40** | **23561** | **428** | **998** | **正式主结果（val 选中）** |

**统一最终评估（P0–P4，2026-06-04+）：**

- 指标：`src/metrics/meps_unified.py`（gate p0：ROC/PR/Brier/F1；F1 阈值仅 val）
- 评估：`scripts/eval_meps_final_candidates.py` → `runs/meps_final_eval/`
- 主表/消融：`scripts/build_meps_final_tables.py`
- 诊断图：`scripts/plot_meps_final_diagnostics.py` → `runs/figures/meps_final/`
- 协议：`docs/MEPS_HYBRID_EVAL_PROTOCOL.md`，`scripts/audit_hybrid_eval_protocol.py`

```bash
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
bash scripts/queue_meps_final_eval_gpu37.sh
# 或分步：eval → build_meps_final_tables → plot → audit
```

**主结果：** **hybrid draw_split w=0.40**（val 选中）。Bootstrap 仅 supplementary（`runs/meps_final_eval/supplementary/`）。

**Paper evidence P0–P4（2026-06-06）：**

- P1 概率指标：`src/metrics/probabilistic.py`（CRPS、pinball、coverage、tail CRPS、zero log loss）→ `meps_unified` / `multi_sample`
- P0 经典基线：`src/baselines/meps_models.py`（two_part_gamma/lognormal、Tweedie、XGB/LGBM two-part、super_learner_cv）→ `scripts/eval_meps_baselines_unified.py` → `runs/meps_baselines/baseline_unified_eval.json`
- P4 Pareto 表：`table_point_forecast.md`、`table_zero_detection.md`、`table_distributional.md`、`pareto_summary.md`、`final_candidates_with_baselines.md`
- P2 合成：`generate_synthetic_v2` + `scripts/eval_synthetic_benchmark.py` → `runs/synthetic_benchmark/`
- P3 降水 proxy：`scripts/eval_unified_benchmark.py` → `runs/precip_benchmark/precip_eval.json`
- 文档：`docs/BENCHMARK_METRICS.md`、`docs/BENCHMARK_PROTOCOL.md`
- 队列：`queue_meps_baselines_unified.sh`、`queue_synthetic_benchmark.sh`、`queue_precip_benchmark.sh`

```bash
bash scripts/queue_meps_baselines_unified.sh   # CPU
bash scripts/queue_synthetic_benchmark.sh    # CPU
bash scripts/queue_precip_benchmark.sh       # GPU optional
# 生成模型 CRPS 需重跑：bash scripts/queue_meps_final_eval_gpu37.sh
```

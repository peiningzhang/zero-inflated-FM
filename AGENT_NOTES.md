# Agent Notes

This directory is the remote execution workspace for the Zero-Inflated Flow Matching project.

The online agent should do concrete implementation and experiments here. Keep documentation lightweight but current.

Rules:

- Append experiment activity to `LOG.md`.
- Summarize completed experiments in `RESULTS.md`.
- Keep `TODO.md` updated as tasks are completed or discovered.
- Prefer reproducible scripts over notebook-only work.
- Save raw logs under `runs/`.
- Do not overwrite useful previous results without recording the reason in `LOG.md`.

GPU execution (gpu37):

- SSH to the node and run jobs directly; do not use `srun` for this project.
- Check idle GPUs first: `ssh gpu37 nvidia-smi`
- Prefer idle devices (e.g. `CUDA_VISIBLE_DEVICES=1`) when GPU 0 is busy.
- Example: `ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && CUDA_VISIBLE_DEVICES=1 /shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python scripts/train.py --config configs/synthetic_zifm.yaml'`
- Batch queue: `ssh gpu37 'cd ... && CUDA_VISIBLE_DEVICES=1 nohup bash scripts/queue_gpu37.sh > runs/queue_logs/nohup.out 2>&1 &'`
- Monitor: `runs/queue_logs/queue_main.log`

Remote path:

```text
/shared/healthinfolab/phz24002/Zero-inflated-FM
```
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

## 2026-05-27 — Detection split clarification (important)

For TabCascade detection reporting in this workspace, use **held-out test split** as primary:

- Train TabCascade on train split.
- Generate synthetic samples with `n = |test|`.
- Compute detection as `DetectionScore(df_test, df_gen_test)`.

NMES (DT encoder, `test_prop=0.2`) reference values:

- Test detection: **0.888** (`runs/tabcascade/nmes_dt/detection_test.json`)
- Train-side (official toy-example style): **0.998**

Note: official `external/tabcascade/toy_example.ipynb` computes detection on `df_trn`, which is useful for repo comparability, but in this project we should treat **test detection** as the main generalization number.

## 2026-05-27 — TabCascade role decision

After DT-encoder test-split runs:
- `nmes`: 0.888
- `phoneme`: 0.888
- `credit_g`: 0.706

Decision: treat TabCascade as a **strong baseline** now.

Do **not** switch primary project backbone to ZI-TabCascade yet; instead:
1. keep current ZIFM pipeline as main method,
2. report TabCascade DT as baseline on matched splits/metrics,
3. only then test lightweight hybridization ideas.

## 2026-05-28 — MEPS gating tree (Exp1 → Exp2 → Exp3)

**Exp1 (diagnostic):** TabCascade MEPS full-table unconditional generation.  
Report TOTEXP22 zero mass, positive tail, correlation vs train.  
Does **not** alone decide backbone.

**Exp2 (conditional Y|X, same metrics as ZIFM):**

- If vanilla TabCascade **≥ ZIFM** on primary conditional metrics → **baseline pressure** → upgrade method.
- Primary: K-sample mean RMSE, positive Wasserstein, pooled zero_mass_error.
- Requires fair `sample(Y|X)` (not unconditional row sample → Y column only).

**Exp3 (zero-aware cascade ablation):**

- If ZI-cascade **clearly beats** vanilla TabCascade on same protocol → **new backbone**.
- If not clearly better → **do not complexify**; keep **ZIFM** as main line.

**Default until Exp2/3 complete:** ZIFM remains primary; TabCascade is candidate strong baseline.

Scripts:

- `scripts/prepare_meps_tabcascade_data.py`
- `scripts/run_meps_tabcascade_exp1.py`
- Output: `runs/tabcascade/meps_dt/exp1_full_table.json`

## 2026-06-01 — ZI-TabCascade (true conditional)

**Phase A (default):** MLP `p(B|X)` + CFM `p(Z|X,B)` on ZIFM-preprocessed `X`. Stages `1a` / `1b` / `2` in `src/zi_tabcascade/`.

- **1a:** quantile bins on `Y>0` only; auxiliary `P(Y=0|X)` at sample time (not semantic zero-aware).
- **1b:** transition — exact-zero class `B=0` + generic positive bins.
- **2:** semantic buckets zero | low | medium | high | tail; `B=0` ⇒ `Y=0`, no high-res.

**Phase B (optional stubs):** `lowres_tabcascade.py`, `highres_tabcascade.py` for official CatCDTD / HighResFlowModel when APIs are verified.

**KNN proxy:** diagnostic only — `scripts/diagnostic/meps_tabcascade_knn_proxy.py` (formerly Exp2 main path).

**MEPS split:** always ZIFM `prepare_meps_arrays` (70/15/15, seed=42). Never TabCascade `DataProcessor` defaults for ZIFM comparisons.

**Gates (see `RESULTS.md`):** Stage 1 RMSE vs KNN; Stage 2 pooled zero < 0.005. Do not claim Stage 1 achieves semantic zero calibration.

**2026-06-02 Wasserstein sweep:** Best ZI-TC = `s2_shared_mlp` (pos.W ~1157 @ K=100). Full tail recipe **failed** (pos.W ~7400). **Mainline gate not met** — keep ZIFM as primary; ZIFM role = zero-inflated baseline / ablation without cascaded buckets.
# RESULTS

> Snapshot: [`STATUS.md`](STATUS.md) (2026-05-26). **Best RMSE:** `meps_zifm_resume` K=200 cal **23563** (beats Tweedie **23610**). **Best distribution:** `e120_tail20` pos. Wass. **~944**.

## Synthetic Benchmark (ZI-LogNormal, n=20000, seed=42)

| Method | Zero-mass error | Pos. Wasserstein | Tail q. error |
|--------|-----------------|------------------|---------------|
| ZIFM | 0.006 | 0.032 | 0.135 |
| Vanilla CFM | 0.339 | 0.712 | 0.290 |

Runs: `runs/synthetic_zifm/`, `runs/synthetic_vanilla_cfm/`.

## MEPS Healthcare Expenditure (HC-243, 2022, TOTEXP22)

**Data:** `data/meps/h243.dta`. Test n=3365, zero rate ≈ 15.8%.

### Prediction baselines (test, one-shot)

| Method | RMSE | MAE | MAPE |
|--------|------|-----|------|
| Tweedie GLM | **23610** | 8690 | 12.83 |
| Super learner | 23869 | 7500 | 7.65 |
| Two-part | 24518 | **7113** | 2.77 |
| XGBoost | 24521 | 7155 | **2.50** |

`runs/meps_baselines/baseline_metrics.json`

### Unified baselines + probabilistic metrics (K=200, seed=42)

| Method | RMSE | CRPS | Pos.W | Tail q |
|--------|------|------|-------|--------|
| two_part_xgb | 23853 | 5990 | 1318 | 10247 |
| two_part_lgbm | 23866 | 5996 | 1397 | 11221 |
| super_learner_cv | 24194 | 6498 | 1373 | 3417 |
| tweedie | 24017 | 6463 | 15025 | 21235 |
| two_part_lognormal | 23907 | 6013 | 2080 | 17094 |

Generative (5-seed): hybrid **23569** RMSE, dist_ft **439** Pos.W — see `final_candidates_with_baselines.md`, `pareto_summary.md`.

`runs/meps_baselines/baseline_unified_eval.json` · Metrics: `docs/BENCHMARK_METRICS.md`

**Note:** CRPS/pinball/coverage on generative rows require re-running `eval_meps_final_candidates.py` (metrics wired in `src/metrics/probabilistic.py`).

### Multi-sample generative evaluation (K draws per X)

Compare **conditional mean** (avg over K), not one-shot only. Script: `scripts/eval_meps_multisample.py`.

| Model | K | Mean RMSE | Mean MAE | One-shot RMSE | Gate p₀ err. | Pos. Wasserstein | Pos. tail q. err. |
|-------|---|-----------|----------|---------------|--------------|------------------|-------------------|
| ZIFM baseline (80 ep, tail=1) | 20 | 25747 | 10940 | 61213 | 0.0037 | 2738 | 19293 |
| ZIFM baseline | 50 | 24711 | 10599 | 35424 | 0.0037 | 2857 | 19360 |
| ZIFM baseline | 100 | **24202** | 10494 | 37215 | 0.0037 | 2866 | 19737 |
| **ZIFM sweep best** (`e120_tail20`) | 50 | **23882** | **9313** | 31732 | 0.0052 | **944** | **8014** |
| ZIFM sweep best | 100 | **23801** | **9309** | 35071 | 0.0052 | **953** | **8115** |

- Multi-sample **reduces RMSE** vs one-shot (e.g. baseline K=100: 24202 vs 37215).
- Sweep winner: `tail_scale=2`, 120 epochs — best positive Wasserstein while gate zero error stays &lt; 0.006.
- Full JSON: `runs/meps_zifm/multisample_metrics.json`, `runs/sweep_meps/e120_tail20/multisample_metrics.json`.

### ZIFM hyperparameter sweep (12 trials)

Ranked by composite score (zero calibration + mean RMSE + positive Wasserstein). Summary: `runs/sweep_meps/sweep_summary.json`. Best: **`e120_tail20`**.

| Rank | Trial | tail_scale | epochs | hidden | ms50 mean RMSE | ms50 pos. Wass. | ms50 gate p₀ err. |
|------|-------|------------|--------|--------|----------------|-----------------|-------------------|
| 1 | e120_tail20 | 2.0 | 120 | 256 | 23882 | 944 | 0.0052 |
| 2 | e200_h512_lg15_lc15 | 1.0 | 200 | 512 | 23718 | 1009 | 0.0052 |
| 3 | e200_h512_steps100_tail05 | 0.5 | 200 | 512 | (see summary) | — | — |

Best config copied to `configs/meps_zifm_best.yaml` → `runs/sweep_meps/e120_tail20/`.

### Refinement (2026-05-26)

| Experiment | K | Mean RMSE | Δ Tweedie | Pos. Wass. | Notes |
|------------|---|-----------|-----------|------------|--------|
| e120_tail20 + isotonic gate | 50 | 24051 | +441 | 1130 | Cal hurts RMSE slightly |
| e200_h512 (rank-2) | 100 | **23690** | +80 | 1053 | Best sweep RMSE (uncal) |
| meps_zifm_resume + isotonic | **200** | **23563** | **−47** | **696** | Resume + calibration |
| meps_zifm_resume + isotonic | 500 | 23602 | −8 | 702 | |

Gate calibration: isotonic on val (`gate_calibration_report.json`). Per-unit zero metric ~0.21 unchanged (Bernoulli sampling); pooled zero mass & reliability improved.

**Figures:** `runs/figures/` — zero calibration, positive density, tail QQ, quantile curves, RMSE vs K.

**Comparison table:** `runs/meps_trial_comparison.json`.

Literature table: [`docs/LITERATURE_MEPS.md`](docs/LITERATURE_MEPS.md).

## TabCascade Official Reproduction (2026-05-27)

**Repo:** `external/tabcascade` @ commit `28f5e0d`  
**Env:** `anaconda3/envs/tabcascade` (Python 3.11, R + rpy2 + disttree)  
**GPU:** gpu33 A100-40GB  
**Script:** `scripts/run_tabcascade_repro.py` (via `scripts/run_tabcascade_gpu33.sh`)

Detection score: **1 = best** (real vs synthetic indistinguishable); **0 = worst**.

### Official DT encoder (paper-aligned)

| Dataset | Encoder | Detection (test) | Detection (train) | Paper ref. | Train (s) | Total (s) |
|---------|---------|------------------|-------------------|------------|-----------|-----------|
| **`nmes`** | **dt** | **0.888** | **0.999** | ~0.982 (paper, likely train-protocol) | 518 | 542 |
| `phoneme` | dt | **0.888** | **1.000** | n/a | 476 | 481 |
| `credit_g` | dt | **0.706** | **0.969** | n/a | 477 | 479 |

Detection is computed on **held-out test**: real test vs `n_test` synthetic samples.  
For comparability, train-side detection is also reported (`toy_example.ipynb` protocol).

Command:

```bash
bash scripts/run_tabcascade_gpu33.sh --dataset nmes --encoder dt --missing-mechanism none \
  --out-dir runs/tabcascade/nmes_dt
python scripts/eval_detection_test_only.py --dataset nmes --out-dir runs/tabcascade/nmes_dt
```

Artifacts: `runs/tabcascade/nmes_dt/metrics.json`, `runs/tabcascade/nmes_dt/detection_test.json`

**Full metric suite** (`scripts/eval_tabcascade_metrics.py`): `runs/tabcascade/nmes_dt/metrics_full.json`  
(Note: `metrics_full.json` detection still reflects pre-fix train split; use `detection_test.json` for test.)

| Metric | Score | Split used | Higher better? |
|--------|-------|------------|----------------|
| Detection | **0.888** | **test** vs synthetic (n=882) | yes |
| Detection (toy / train) | 0.998 | train vs synthetic | yes |
| ML efficiency \|RMSE diff\| | **0.060** | **test** (real vs syn LGBM) | lower |
| Alpha precision | **0.979** | train vs synthetic | yes |
| Beta recall | 0.731 | train vs synthetic | yes |
| SDMetrics column shape (avg) | **0.990** | train vs synthetic | yes |
| SDMetrics pair trend (avg) | **0.981** | train vs synthetic | yes |
| Jensen–Shannon (avg cat) | 0.009 | train vs synthetic | lower |
| Wasserstein (avg num) | 0.004 | train vs synthetic | lower |
| Correlation L2 diff | 0.375 | train vs synthetic | lower |
| DCR share | 0.985 | gen→train vs gen→test | ~0.5 ideal |
| MIA | 0.879 | train/test membership | higher = more private |

Train / val / test sizes: 3083 / 441 / 882.

### GMM encoder fallback (no R; not paper-comparable)

| Dataset | Encoder | Detection | Train (s) |
|---------|---------|-----------|-----------|
| `nmes` | gmm | 0.314 | 496 |
| `phoneme` | gmm | 0.735 | 462 |
| `credit_g` | gmm | 1.000† | 470 |

†GMM `credit_g` eval likely invalid (0.06s eval time). Use DT encoder + `tabcascade` env for official numbers.

**Decision:** Use TabCascade as a **strong baseline first**, not immediate backbone replacement.

Rationale from DT test-split results:
- `nmes` and `phoneme` are strong (both ~0.888), so TabCascade is a credible baseline for mixed-type/ZI tabular generation.
- `credit_g` is moderate (0.706) and more brittle on small categorical-heavy data.
- Current ZIFM pipeline already has strong MEPS-specific controls (zero-gate calibration, tail metrics, RMSE tracking). Replacing backbone now would increase integration risk before ablation clarity.

Recommended next step:
- Keep current ZIFM as primary method.
- Add TabCascade (DT) as official external baseline in comparison tables.
- Prototype a minimal **ZI-TabCascade hybrid** only after baseline table is stable (e.g., gate-calibrated sampling over TabCascade outputs).

---

## MEPS Exp1 Diagnostic + Exp2 Setup (2026-05-28)

TabCascade Exp1 full run completed on MEPS (`runs/tabcascade/meps_dt/exp1_full_table.json`).

### Exp1 diagnostic metrics (TabCascade, unconditional full-table)

| Metric | Value |
|--------|------:|
| `p0_true` | 0.1504 |
| `p0_pred` | 0.1508 |
| `zero_mass_error` | **0.00038** |
| `positive_wasserstein` | **634.19** |
| `tail_quantile_error` | **987.88** |
| `corr_l2_norm_diff` (gen vs train) | 0.0540 |

Runtime: train ~480.7s, total ~484.6s.

### Side-by-side (diagnostic distribution metrics only)

Compared against ZIFM resume calibrated run (`runs/meps_zifm_resume/multisample_cal.json`, K=100):

| Metric | TabCascade Exp1 | ZIFM resume (K=100, cal) |
|--------|----------------:|-------------------------:|
| zero metric | `zero_mass_error` = **0.00038** | `zero_mass_error_pooled` = 0.01087 |
| positive Wasserstein | **634.19** | 692.27 |
| tail metric | `tail_quantile_error` = **987.88** | `positive_tail_quantile_error` = 1032.65 |

Interpretation: Exp1 shows strong marginal/diagnostic fit for TabCascade.  
Caveat: this is not the final gating comparison, because Exp1 is unconditional while ZIFM table is conditional multi-sample `Y|X`.  
Next: run Exp2 with a fair TabCascade conditional protocol and compare on identical conditional metrics.

### Exp2 conditional Y|X (TabCascade, KNN-resampled from synthetic joint pool)

Run: `runs/tabcascade/meps_dt/exp2_conditional_metrics.json`  
Protocol note: approximate conditional sampler from TabCascade joint pool (nearest-neighbor in X), evaluated with the same `compute_multisample_metrics` function as ZIFM.

| Model | K | Mean RMSE | Zero mass error (pooled) | Pos. Wasserstein | Pos. tail q. err. |
|-------|---|-----------|---------------------------|------------------|-------------------|
| TabCascade Exp2 | 50 | 26462 | 0.01163 | 920 | 3261 |
| TabCascade Exp2 | 100 | 26233 | 0.01197 | 848 | 3263 |
| TabCascade Exp2 | 200 | 26289 | 0.01192 | 858 | 3108 |
| ZIFM resume (cal) | 100 | **23731** | **0.01087** | 692 | **1033** |
| ZIFM resume (cal) | 200 | **23563** | **0.01121** | **696** | **1112** |

Interim gating read (Exp2): on primary conditional metrics, TabCascade Exp2 is below ZIFM resume; no baseline-overwrite pressure from this run.

### Exp3 zero-aware cascade ablation (TabCascade backbone)

Run: `runs/tabcascade/meps_dt/exp3_ablation_metrics.json`  
Methods:
- `vanilla`: Exp2 conditional KNN protocol from TabCascade joint pool.
- `zero_aware`: add gate `p0(X)` (logistic on real train), then sample positive values from positive-only neighbors.

| Method | K | Mean RMSE | Zero mass error (pooled) | Pos. Wasserstein | Pos. tail q. err. |
|-------|---|-----------|---------------------------|------------------|-------------------|
| Vanilla | 100 | 26258 | 0.01182 | **850.1** | 3221.4 |
| Zero-aware | 100 | **26100** | **0.00379** | 865.2 | **3077.1** |
| Vanilla | 200 | **26177** | 0.01226 | 846.4 | 3138.4 |
| Zero-aware | 200 | 26196 | **0.00377** | **825.3** | **2297.8** |

Readout:
- Zero-aware strongly improves pooled zero-mass calibration.
- On conditional fit, gains are mixed by K (K=100 RMSE better, K=200 RMSE slightly worse).
- Positive-shape metrics are mixed as well (K=200 improves, K=100 slightly degrades Wasserstein).

Gating decision (Exp3 criterion): **no clear overall win** of zero-aware cascade over vanilla TabCascade across primary metrics; keep ZIFM as the main line for now.

---

## Precipitation

| Method | Zero-mass error | Pos. Wasserstein |
|--------|-----------------|------------------|
| ZIFM | 0.0018 | 0.075 |
| Vanilla CFM | 0.089 | 0.136 |

`runs/precip_zifm/`, `runs/precip_vanilla_cfm/`.

---

## Audit note: TabCascade MEPS interpretation (2026-05-28)

Raw JSON metrics and scripts were inspected. The following caveats should be used when interpreting TabCascade MEPS results.

### What is reliable

- Official DT encoder runs are credible for official datasets:
  - `nmes`: held-out test detection `0.888`, train/toy detection `~0.998`.
  - `phoneme`: held-out test detection `0.888`, train/toy detection `1.000`.
  - `credit_g`: held-out test detection `0.706`, train/toy detection `0.969`.
- GMM fallback is not paper-comparable; `credit_g` GMM detection `1.000` should not be trusted.
- MEPS Exp1 is a legitimate full-table TabCascade diagnostic. It gives strong `TOTEXP22` marginal quality:
  - zero-mass error `0.00038`;
  - positive Wasserstein `634`;
  - tail quantile error `988`.

### What should not be overstated

- MEPS Exp2 is not native conditional TabCascade. It is joint TabCascade generation followed by KNN resampling from a synthetic pool.
- MEPS Exp3 is not a trained ZI-TabCascade. It is a post-hoc logistic zero gate plus positive-neighbor resampling.
- Current MEPS conditional proxy is weaker than ZIFM:
  - TabCascade KNN conditional RMSE around `26.1k-26.3k`;
  - ZIFM calibrated K=200 RMSE `23.563k`.

### ZI-TabCascade (trained conditional cascade, ZIFM split, K=50)

**Protocol:** `p(Y|X) ≈ p(B|X) p(Z|X,B)` with MLP low-res + CFM high-res on `log1p(Y)`. No joint pool, no KNN. Split: 70/15/15, seed=42, n_test=3365. Scripts: `scripts/train_zi_tabcascade.py`, `scripts/eval_zi_tabcascade.py`.

| Stage | Description | Mean RMSE | Pos. Wass. | Pooled zero err. | Stage gate |
|-------|-------------|-----------|------------|------------------|------------|
| **1a** | Generic positive bins + aux zero head | **23715** | 2200 | **0.0013** | RMSE ✓; pos. Wass. ✗ (<850) |
| **1b** | Generic bins + exact-zero class | **23648** | 1875 | 0.0072 | RMSE ✓; pos. Wass. ✗ |
| **2** | Semantic zero/low/med/high/tail | **23666** | 1358 | **0.0042** | Zero ✓ (<0.005); pos. Wass. ✗ |
| KNN diagnostic (Exp2, TabCascade split) | joint pool + KNN | ~26200 @ K=100 | ~850 | ~0.012 | diagnostic only |
| **ZIFM resume** (cal, K=200) | reference | **23563** | — | ~0.005 | mainline |
| **Tweedie** | reference | **23610** | — | — | baseline |

**Stage 1 pre-registered gate** (beat KNN: RMSE<26k, pos. Wass.<850): RMSE passed for all stages; positive Wasserstein did **not** pass (best stage 2: 1358).

**Stage 2 zero gate** (pooled zero err < 0.005): passed for **1a** and **2**; **1b** marginal fail (0.0072).

Runs: `runs/zi_tabcascade/{synthetic,meps}_{1a,1b,2}/`. Figures: `runs/figures/zi_tabcascade/`.

### ZI-TabCascade Wasserstein sweep (2026-06-02)

Multi-K eval (`--k-values 50 100 200`), bucket diagnostics, shared encoder + tail-aware training. Full table: `runs/zi_tabcascade/sweep_comparison.json`.

| Model | K | Mean RMSE | Pos. Wass. | Tail q. err. | Pooled zero |
|-------|---|-----------|------------|--------------|-------------|
| meps_2 (legacy) | 100 | 23633 | 1315 | 7733 | 0.0057 |
| meps_2 (legacy) | 200 | 23499 | 1345 | 7688 | 0.0054 |
| **s2_shared_mlp** (best ZI-TC) | 100 | **23598** | **1157** | 7323 | **0.0019** |
| **s2_shared_mlp** | 200 | **23548** | **1163** | 7379 | **0.0023** |
| s2_shared_tail (full recipe) | 100 | 25182 | 7397 | 32164 | 0.020 |
| ZIFM resume (cal) | 100 | 23731 | **692** | **1033** | 0.0109 |
| ZIFM resume (cal) | 200 | **23563** | **696** | **1112** | 0.0112 |

**Findings:**
- **K scaling alone** does not fix pos. Wass. (legacy stage 2: 1287→1345 from K=50→200).
- **Shared MLP encoder** modestly improves pos. Wass. (1358→**1157** @ K=100) with RMSE ~23600 and better zero calibration.
- **Full tail recipe** (`tail_scale=2`, weighted CFM, oversample, replay) **destabilized** training (pos. Wass. ~7400, RMSE ~25k); needs lighter tuning.
- **Bucket diag (legacy meps_2):** tail bucket B=4 within-bucket Wass. ~20k — primary distribution bottleneck.

**Pre-registered mainline gate:** pos. Wass. ≤900 @ K=100 and ≤850 @ K=200, RMSE ≤23800 @ K=100, pooled zero <0.005 → **NOT MET** (best pos. Wass. 1157). **ZIFM remains mainline.**

### ZI-TabCascade light sweep @ K=100 (2026-06-02)

Fixed **K=100** protocol, full metrics in `metrics_k100.json`, auto bucket diagnostics. No aggressive tail weighting.

| Model | RMSE | MAE | Pooled zero | Subgroup zero | Pos. Wass. | Tail q. err. |
|-------|------|-----|-------------|---------------|------------|--------------|
| s2_shared_mlp | 23579 | 8510 | 0.0021 | 0.0026 | 1120.9 | 6664 |
| s2_light_w | 23580 | 8060 | 0.0095 | 0.0096 | 2002.8 | 12649 |
| **s2_dual_tail** | 23861 | 9325 | **0.0011** | 0.0088 | **952.7** | **1562** |
| s2_light_dual_cal | 23583 | 8978 | 0.0108 | 0.0107 | 984.2 | 4699 |
| ZIFM resume (cal) | 23731 | 9136 | 0.0109 | — | **692.3** | **1033** |

**Findings:** **Separate tail CFM head (B=4)** best pos. Wass. so far (1157→**953**); tail q. err. drops sharply. Light bucket weights alone hurt. Dual head + bucket cal also beats shared MLP (984). Gate ~900 pos. Wass. **not yet met**; dual_tail RMSE ~23861.

Table: `runs/zi_tabcascade/k100_comparison.json`. Log: `runs/queue_logs/zi_tc_light_sweep.log`.

### Dual-tail K=200 stability + hybrid mean calibration (2026-06-02)

**Step 1 — K=200 eval** (`runs/zi_tabcascade/k200_comparison.json`):

| Model | K | RMSE | Pos. Wass. | Tail q. | Pooled zero |
|-------|---|------|------------|---------|-------------|
| s2_dual_tail | 200 | 23743 | **975.5** | **1619** | 0.0022 |
| s2_dual_tail | 100 | ~23861* | ~953* | ~1562* | 0.0011 |
| s2_light_dual_cal | 200 | 23594 | 1040.3 | 5212 | 0.0103 |
| ZIFM resume (cal) | 200 | 23563 | **696** | **1112** | 0.0112 |

\*Earlier K=100 checkpoint eval; re-samples vary slightly (Pos.W ~953–1013).

**Conclusion:** Dual-tail **distribution gain is stable at K=200** (Pos.W ~975, tail q. ~1.6k vs shared MLP ~7.3k).

**Step 2 — Hybrid** (`s2_dual_tail_hybrid`: shared mean head + mild log-blend, tail shape residual):

| K | RMSE | Pos. Wass. | Notes |
|---|------|------------|-------|
| 100 | **23607** | 2065 | RMSE improved vs dual_tail; **distribution collapsed** |
| 200 | **23611** | 2069 | Same — blend too strong for Pos.W |

**Next:** Keep `s2_dual_tail` as best variant; retry hybrid with **lower** `mean_blend_common` (~0.05–0.08), **no** tail mean pull (`mean_blend_tail=0`), or mean calibration **only on B=1–3**.

Code: `src/zi_tabcascade/mean_cal.py`, `scripts/compare_zi_tc_metrics.py`, `scripts/queue_zi_tc_dual_next_gpu37.sh`. Log: `runs/queue_logs/zi_tc_dual_next.log`.

### Residual ZI-TabCascade (ZIFM shortcut, 2026-06-02)

Implemented:
- frozen ZIFM sampler: `src/zifm/frozen_sampler.py`
- residual head on `delta = log1p(Y) - log1p(Y_base)`: `DeltaHighResCFM` in `src/zi_tabcascade/highres_cfm.py`
- trained residual model (Variant A): `src/zi_tabcascade/residual_model.py`
- blend-only residual eval (Variant B): `scripts/eval_zi_tabcascade_residual.py`

| Model | K | RMSE | MAE | Pooled zero | Subgroup zero | Pos. Wass. | Tail q. err. |
|------|---|------|-----|-------------|---------------|------------|--------------|
| residual_meps (A) | 100 | 23724 | 7493 | 0.0992 | 0.1004 | 3157.1 | 21769.6 |
| residual_meps (A) | 200 | 23735 | 7510 | 0.0992 | 0.1004 | 3114.7 | 21482.0 |
| residual_blend (B, best alpha in grid) | 100 | 23658 | 8344 | 0.0778 | 0.0783 | 2327.5 | 14967.4 |
| residual_blend (B, best alpha in grid) | 200 | 23679 | 8320 | 0.0784 | 0.0789 | 2333.6 | 15530.5 |
| s2_dual_tail | 100 | 24069 | 9463 | 0.0005 | 0.0090 | 1013.2 | 1730.5 |
| ZIFM resume (cal) | 100 | 23731 | 9136 | 0.0109 | — | **692.3** | **1032.6** |

**Residual outcome:** current residual variants are **not competitive** on distribution and zero calibration (large pooled/subgroup zero errors and much higher positive Wasserstein). The best residual row is still clearly behind `s2_dual_tail` and ZIFM.

### Decision

**ZIFM remains mainline** (pos. Wass. ~692). **ZI-TabCascade `s2_dual_tail`** is the strongest distribution candidate (pos. Wass. ~953 @ K=100, best pooled zero). Continue dual-tail RMSE tuning before Phase B official modules.

### ZIFM positive-FM transplant (2026-06-02)

High-res `HighResCFM` replaced with ZIFM-identical `VelocityMLP` + `cfm_loss` + `integrate_velocity` (`highres_backend: zifm`, `tail_scale=2`, `lr=5e-4`).

| Run | K | RMSE | Zero pooled | Pos.W | Tail q |
|-----|---|------|-------------|-------|--------|
| ZIFM resume (cal) | 100 | 23731 | 0.0109 | **692** | 1033 |
| ZIFM-FM-2bin | 100 | 23699 | 0.0183 | 2519 | 13633 |
| ZIFM-FM-dualtail | 100 | 23912 | 0.0074 | 1436 | 8609 |
| s2_dual_tail | 100 | 24069 | 0.0005 | 1013 | 1731 |
| meps_1b_2bin (CFM) | 100 | 24171 | 0.0166 | 1903 | 5798 |

**Interpretation:** Same FM module inside cascade ≠ ZIFM marginals → investigate cascade **low-res gate / sampling**, not only high-res CFM code. Dual-tail + ZIFM FM does not yet beat dual-tail CFM.

### Gate / FM forced diagnostics (2026-06-02)

`scripts/diagnose_zi_tc_gate_fm.py` → `gate_fm_diag_k100.json` per run.

| ZIFM-FM-2bin mode | Pos.W | Notes |
|-------------------|-------|-------|
| cascade_lowres | 2537 | baseline |
| oracle_gate | 2555 | true Y>0 gate — **no improvement** |
| zifm_baseline | 705 | reference |
| transplant FM on y>0 (no mix) | 2542 | vs ZIFM ckpt **715** |

Transform audit: log1p/2 forward/inverse **identical** to ZIFM (max diff 0).

**Takeaway:** 2-bin failure is dominated by **cascade-trained FM weights**, not gate mixing alone. Dual-tail: oracle gate helps (~1482→1358) but FM gap vs ZIFM checkpoint remains (~1405 vs ~711 on y>0 units).

### ZIFM architecture ablation (2026-06-03)

End-to-end ZIFM variants via `src/zifm/nets.py` (`build_zifm_models`): **V1 enc** (shared residual `MLPEncoder`), **V2 deep** (h=512, gate 4L / velocity 6L). Training: 120 ep, `tail_scale=2`, `lr=1e-3`, MEPS ZIFM split. Eval: `scripts/eval_meps_multisample.py` + isotonic gate cal.

| Model | K | Cal | Mean RMSE | Zero pooled | Pos.W | Tail q |
|-------|---|-----|-----------|-------------|-------|--------|
| **meps_zifm_resume** (ref) | 200 | yes | **23563** | 0.0112 | **696** | **1112** |
| ZIFM enc | 200 | yes | 23769 | 0.0124 | 3092 | 17473 |
| ZIFM deep | 200 | yes | 23748 | 0.0121 | 3446 | 19796 |
| meps_zifm_resume | 100 | yes | 23731 | 0.0109 | 692 | 1033 |
| ZIFM enc | 100 | yes | 23774 | 0.0125 | 3169 | 18235 |
| ZIFM deep | 100 | yes | 23879 | 0.0127 | 3505 | 19913 |

Artifacts: `runs/zifm_arch/{enc,deep}_meps/`, comparison JSON `runs/zifm_arch/comparison_k{100,200}_cal.json`.

**RMSE-first decision:** Neither V1 nor V2 beats `meps_zifm_resume` on primary metric (K=200 cal RMSE). Zero pooled stays &lt; 0.015 (hard constraint OK) but **Pos.W / tail q regress sharply** — complexification hurts positive distribution, not zero mass.

**Next (deferred):** V3 `dual_vel_zifm` and 80-ep resume @ 5e-4 only if revisiting tail-specific arms; **do not** merge dual-tail cascade until native ZIFM RMSE improves.

### Log-standardized ZIFM + SDPM target-space refinement (2026-06-03)

**Active branch:** `configs/meps_zifm_logstd.yaml` → `runs/meps_zifm_logstd/` (`configs/meps_zifm_active.yaml` points here).

**Target transform:** \(z_{\text{raw}}=\ln(1+y/2)\); \(\hat z=(z_{\text{raw}}-\mu)/\sigma\) with \(\mu,\sigma\) from train \(Y>0\) (≈ 7.04, 1.75). CFM trains in \(\hat z\); sampling inverts then gate. Not architecture scaling.

**Baseline logstd (120 ep, `lr=1e-3`, isotonic gate cal, MEPS test):**

| K | Mean RMSE | MAE | Zero pooled | Pos.W | Tail q |
|---|-----------|-----|-------------|-------|--------|
| 100 | 23711 | 9077 | 0.0109 | 428 | 1990 |
| 200 | 23608 | 9016 | 0.0107 | 431 | 1906 |

Compare **meps_zifm_resume** K=200 cal: RMSE **23563**, Pos.W **696**, tail q **1112**.

#### Post-hoc validation refinements (fit on val K=50, eval test)

Applied in standardized **z** on positive samples only (`src/zifm/target_refinement.py`).

| Refinement | K | RMSE | MAE | Zero pooled | Pos.W | Tail q |
|------------|---|------|-----|-------------|-------|--------|
| (none) | 100 | 23711 | 9077 | 0.0109 | 428 | 1990 |
| (none) | 200 | 23608 | 9016 | 0.0107 | 431 | 1906 |
| affine \(z'=az+b\) | 100 | 23655 | 9083 | 0.0103 | **397** | 2052 |
| affine | 200 | 23685 | 9016 | 0.0102 | **355** | 2370 |
| piecewise affine (q80/q95) | 100 | 23802 | 9127 | 0.0101 | 501 | 3440 |
| piecewise affine | 200 | 23639 | 9154 | 0.0104 | 550 | 3668 |
| quantile match (q50/90/95/99) | 100 | 23645 | **9018** | 0.0107 | 1781 | 2502 |
| quantile match | 200 | **23597** | **8982** | 0.0103 | 1761 | 2487 |

Artifacts: `runs/meps_zifm_logstd/refinement/test_{affine,piecewise_affine,quantile_match}_steps50.json`, `target_refinement_*.json`.

**RMSE-first:** `quantile_match` @ K=200 beats unrefined logstd by ~11 points; still ~34 above `meps_zifm_resume`. **Pos.W:** `affine` best among refinements.

#### Training `tail_scale` grid (120 ep, log_standardize, K=100 cal)

| tail_scale | Mean RMSE | Zero pooled | Pos.W | Tail q |
|------------|-----------|-------------|-------|--------|
| 1.0 | 23706 | 0.0109 | 496 | 2363 |
| 1.5 | 23690 | 0.0107 | 452 | 2276 |
| **2.0** (logstd default) | 23711 | 0.0109 | **428** | **1990** |
| 2.5 | 23749 | 0.0093 | 525 | 2557 |
| 3.0 | 23681 | 0.0101 | 501 | 2086 |

Runs: `runs/meps_zifm_logstd_ts{1p0,1p5,2p5,3p0}/`; `tail_scale=2.0` uses `runs/meps_zifm_logstd/`.

#### K / NFE sweep (logstd + quantile_match refinement, test)

| K | sample_steps | Mean RMSE | MAE | Zero pooled | Pos.W | Tail q |
|---|--------------|-----------|-----|-------------|-------|--------|
| 500 | 20 | **23550** | 8760 | 0.0102 | 1860 | 1755 |
| 1000 | 20 | 23556 | 8772 | 0.0102 | 1877 | 2029 |
| 1000 | 100 | 23546 | 9078 | 0.0103 | 1937 | 3247 |

Full grid: `runs/meps_zifm_logstd/refinement/k_nfe_sweep.json`. Prefer **large K, steps=20** for RMSE.

#### SDPM continuous zero latent (ablation)

| Gate sampling | Gate Brier | Zero pooled | Val mean RMSE |
|---------------|------------|-------------|---------------|
| Bernoulli (production) | 0.0995 | 0.0011 | 24810 |
| Continuous latent | 0.0995 | **0.1426** | 24893 |

**Do not** replace Bernoulli gate until zero calibration matches.

**Decision:** Mainline = **logstd ZIFM + isotonic gate**; inference optional **quantile_match** (RMSE) or **affine** (Pos.W). Defer cascade merge; optional logstd **80 ep resume @ 5e-4** for fair comparison to `meps_zifm_resume`.

### Three high-risk ZIFM branches (2026-06-03, MEPS test)

No architecture scaling; no TabCascade dual-tail. Active pretrain branch: **logstd** (`runs/meps_zifm_logstd`). Configs: `configs/branches/*.yaml`. Full grids: `runs/branches/*/branch_eval_test.json`.

**Reference:** `meps_zifm_resume` K=200 cal RMSE **23563**, Pos.W **696**, tail q **1112**. Logstd K=200 cal RMSE **23608**, Pos.W **431**, tail q **1906**.

#### 1. Conditional residual ZIFM

Train `μ(x), σ(x)` on `log1p(y/2)`; FM on `r=(log₁p(y/c)-μ)/σ`; Bernoulli gate (120 ep + 20 ep moment pretrain). Gate isotonic on val.

| K | steps | RMSE | MAE | Zero pooled | Pos.W | Tail q | q90 err | q95 err | q99 err |
|---|-------|------|-----|-------------|-------|--------|---------|---------|---------|
| 100 | 50 | 23603 | 8776 | 0.0098 | 676 | 2356 | 1344 | 4021 | 1704 |
| **200** | **50** | **23528** | **8767** | 0.0104 | 630 | 2140 | 1203 | 3852 | 1365 |
| 500 | 50 | 23543 | 8751 | 0.0103 | 612 | 1921 | 1124 | 3691 | 949 |
| 200 | 20 | 23578 | 8487 | 0.0103 | 1280 | 7185 | 2732 | 7050 | 11773 |

**Best branch RMSE** at K=200; prefer **steps=50** (steps=20 degrades tail/Pos.W).

#### 2. Body–tail mixture

Frozen logstd body + `TailExceedanceHead`; val grid on tail mass / severity. Thresholds: train q90 (body_tail_meps) and q95 (body_tail_q95_meps).

| Variant | K | steps | RMSE | Zero pooled | Pos.W | Tail q | q99 err |
|---------|---|-------|------|-------------|-------|--------|---------|
| q90 | 200 | 20 | 23671 | 0.0104 | 1393 | 4027 | 4036 |
| q95 | 200 | 20 | 23645 | 0.0102 | 1183 | 4604 | 3609 |

Does not beat logstd or cond_residual on RMSE/tail; **deprioritized**.

#### 3. Distributional fine-tuning

Init `meps_zifm_logstd`; gate frozen; 40 ep @ 5e-4 with CFM + energy + tail-quantile penalties; checkpoint selected by val composite `0.4·RMSE + 0.3·Pos.W + 0.3·tail_q` (best epoch **5**).

| K | steps | RMSE | MAE | Zero pooled | Pos.W | Tail q | q90 err |
|---|-------|------|-----|-------------|-------|--------|---------|
| 200 | 20 | 23702 | 9048 | 0.0105 | **434** | **1189** | 1060 |
| 500 | 20 | 23586 | 8966 | 0.0100 | 437 | 1093 | 1124 |
| 500 | 50 | 23620 | 9369 | 0.0099 | 1009 | 6643 | 2909 |

Strongest **Pos.W / tail q** among branches at steps=20; RMSE not best.

#### Branch decision (multi-objective)

| Goal | Leader |
|------|--------|
| RMSE @ K=200 | **cond_residual**, steps=50 (23528; still above resume 23563) |
| Pos.W + tail @ low NFE | **dist_ft**, steps=20 |
| Body-tail calibration | No go |

#### 4. Conservative hybrid (cond_residual + dist_ft samples, 2026-06-04)

**Method:** `draw_split` — shared cond gate zeros; last `round(w·K)` draws from `dist_ft` (steps=20), rest from `cond_residual` (steps=50). Val cap **`max_w_dist=0.4`** → selected **w=0.40** (`feasible_rmse_min_tail` on val grid).

| Config | K | RMSE | Zero pooled | Pos.W | Tail q |
|--------|---|------|-------------|-------|--------|
| cond_residual (ref) | 200 | **23528** | 0.0104 | 630 | 2140 |
| dist_ft (ref) | 200 | 23702 | 0.0105 | **434** | **1189** |
| **hybrid val w=0.40** | 200 | **23561** | 0.0098 | **428** | **998** |
| hybrid val w=0.40 | 500 | 23548 | 0.0103 | 415 | 1108 |

**Unified eval (official):** `runs/meps_final_eval/final_candidates_eval.json` — gate metrics from **p0(x) only**; F1 threshold fit on **validation**; test K=200, seeds 42/142/242/342/442 (mean ± std in `final_candidates_table.md`). Hybrid shares cond_residual gate (gate AUC/F1 identical; positive metrics differ). Protocol: [`docs/MEPS_HYBRID_EVAL_PROTOCOL.md`](docs/MEPS_HYBRID_EVAL_PROTOCOL.md).

**Legacy uncertainty run:** `runs/branches/final_candidates_uncertainty.json` (bootstrap wide CIs; supplementary only).

**Interpretation:** Validation selects **w=0.40**; test RMSE **+33** vs cond_residual, tail q / Pos.W at **dist_ft** level — **official mainline** hybrid.

**Next:** optional cond_residual 80 ep low-lr resume. **Do not** resume TabCascade dual-tail or encoder/deep arch sweeps.
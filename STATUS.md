# Project status snapshot

**Last updated:** 2026-05-26 (refinement phase)  
**Workspace:** `/shared/healthinfolab/phz24002/Zero-inflated-FM`  
**Environment:** `/shared/healthinfolab/phz24002/anaconda3/envs/zifm`

---

## Latest: refinement phase (complete)

| Step | Status | Notes |
|------|--------|--------|
| Gate calibration (temperature + isotonic) | Done | Isotonic wins on val Brier; saved per run as `gate_calibration.json` |
| Large-K inference (100–500) | Done | See `multisample_large_k.json`, `multisample_cal.json` |
| Resume train from `e120_tail20` (+80 ep) | Done | `runs/meps_zifm_resume/` |
| Rank-2 vs rank-1 comparison | Done | `runs/meps_trial_comparison.json` |
| Paper figures | Done | `runs/figures/*.png` |

**Tweedie prediction RMSE (reference): 23610**

### Best RMSE (multi-sample mean, test)

| Model | K | Calibrated | Mean RMSE | Δ vs Tweedie | Pos. Wass. |
|-------|---|------------|-----------|--------------|------------|
| **meps_zifm_resume** | 200 | yes | **23563** | **−47** | 696 |
| meps_zifm_resume | 500 | yes | 23602 | −8 | 702 |
| e200_h512_lg15_lc15 | 100 | no | 23690 | +80 | 1053 |
| e120_tail20 | 100 | no | 23801 | +192 | **953** |

### Gate calibration

- Method: **isotonic** (val Brier 0.099 vs 0.101 uncalibrated).
- **Marginal** p₀ and gate Brier improve; **per-unit** `|frac_zero_K − I(Y=0)|` stays ~0.21 because Y>0 units still receive zeros at rate ≈ p₀(X) under Bernoulli sampling.
- For paper: report **reliability diagram** (`zero_calibration.png`) and pooled zero mass (good), not per-unit metric alone.

### Production checkpoints

| Role | Path |
|------|------|
| Best distribution / sweep winner | `runs/sweep_meps/e120_tail20/` + `configs/meps_zifm_best.yaml` |
| Best RMSE (beats Tweedie) | `runs/meps_zifm_resume/` + `configs/meps_zifm_resume.yaml` |
| Best RMSE among sweep (no resume) | `runs/sweep_meps/e200_h512_lg15_lc15/` |

---

## Figures (`runs/figures/`)

| File | Content |
|------|---------|
| `zero_calibration.png` | Reliability: raw vs isotonic gate |
| `positive_density.png` | log(1+Y) density true vs sampled |
| `tail_qq_calibrated.png` | QQ positive tail |
| `quantile_error_curves.png` | α vs quantile error |
| `rmse_vs_k.png` | Mean RMSE vs K (+ Tweedie line) |
| `trial_comparison_bars.png` | e120_tail20 vs e200_h512 |

---

## Reproduce

```bash
# Full refinement pipeline (gpu37)
ssh gpu37 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  CUDA_VISIBLE_DEVICES=1 bash scripts/queue_refinement_gpu37.sh'

# Plots only
python scripts/plot_meps_results.py
```

See `LOG.md` for detailed commands.

---

## Latest: TabCascade official reproduction (2026-05-27)

Small-subset TabCascade reproduction is complete.

| Step | Status | Notes |
|------|--------|-------|
| Clone official repo | Done | `external/tabcascade @ 28f5e0d` |
| Smoke test | Done | `credit_g`, 500 steps |
| GMM fallback runs | Done | `nmes`, `phoneme`, `credit_g`; not paper-comparable |
| Official DT encoder run | Done | `nmes` with `envs/tabcascade` |
| Full NMES metrics | Done | `runs/tabcascade/nmes_dt/metrics_full.json` |

### Main TabCascade result

| Dataset | Encoder | Detection | Protocol | Train time | Total time |
|---------|---------|-----------|----------|------------|------------|
| `nmes` | DT | 0.888 | held-out test | 518s | 542s |
| `nmes` | DT | ~0.998 | train/toy protocol | 518s | 542s |

Paper reference for NMES detection is about 0.982, likely closer to the train/toy protocol than held-out test detection.

### Interpretation

- Official DT encoder matters; GMM fallback underestimates quality and is not paper-comparable.
- `nmes` is the most relevant official dataset to healthcare expenditure.
- TabCascade should be treated as a strong baseline/backbone candidate.

### Next

- Run one more official DT-encoder dataset (`phoneme` or `credit_g`; `adult` optional).
- Investigate suspicious `credit_g` GMM detection score of 1.000.
- Decide whether TabCascade is related work, a strong baseline, or the backbone for ZI-TabCascade / cascaded ZIFM.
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

### Decision

Use TabCascade as strong related work and a full-table baseline. Do not claim current Exp2/Exp3 are true conditional TabCascade or true ZI-TabCascade. A real ZI-TabCascade would require a new trained conditional/zero-aware implementation.
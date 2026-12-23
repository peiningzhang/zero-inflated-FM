# MEPS hybrid evaluation protocol

## Frozen main method

- **Model**: validation-selected conservative hybrid (`draw_split`)
- **Weight**: `w_dist = 0.40` (fixed for all test reporting)
- **Selection**: validation grid only — see `runs/branches/hybrid_conservative/hybrid_calibration.json`

## What was chosen on validation

| Item | Source | Test leakage? |
|------|--------|---------------|
| `w_dist` | Grid on val (`fit_hybrid_conservative.py`, `max_w_dist=0.4`) | No |
| Gate isotonic calibration | cond_residual val (`gate_calibration.json`) | No |
| F1 threshold (per candidate) | Max F1 on val `p0(x)` | No |

**Test set is not used** for `w_dist`, gate calibration, or F1 thresholds.

## Fixed test configuration

| Parameter | Value |
|-----------|-------|
| K (main table) | 200 |
| cond FM steps | 50 |
| dist FM steps | 20 |
| `blend_mode` | `draw_split` |
| `w_dist` | 0.40 |
| Seeds | 42, 142, 242, 342, 442 |
| Zero gate | cond_residual gate + calibration |

## draw_split (implementation)

Shared Bernoulli zeros: `u < p0(x)` → Y=0, else positive draw.

For each unit, K samples:

- First `K - round(w_dist * K)` draws: cond_residual FM (steps=50)
- Last `round(w_dist * K)` draws: dist_ft FM (steps=20)

Code: `src/zifm/hybrid_conservative.py` — `sample_hybrid_positive_cache`, `blend_cached_samples(..., mode="draw_split")`.

## Shared zero gate

Hybrid uses **cond_residual** `ZeroGateMLP` and the same `gate_calibration.json`.

Therefore on test:

- `gate_roc_auc`, `gate_pr_auc`, `gate_brier`, `gate_f1` for **hybrid** and **cond_residual** should match (up to float noise).
- RMSE, positive KS, Wasserstein, tail quantile errors **can differ** (positive generator changed).

Unified eval documents this in `final_candidates_eval.json` per candidate `gate_note`.

## Zero metrics in unified eval

- Label: `1[y == 0]`
- Score: calibrated `p0(x)` only — **not** sample zero frequency
- `diagnostic_p0_pred_sample` may appear in JSON but is excluded from main tables

## NFE per draw

`nfe_per_draw = ((K - k_dist) * 50 + k_dist * 20) / K` with `k_dist = round(0.4 * K)`.

## Metric tiers and Pareto framing

No single model dominates all objectives. Report three tiers:

| Tier | Table | Emphasis |
|------|-------|----------|
| Point | `table_point_forecast.md` | RMSE, MAE |
| Zero | `table_zero_detection.md` | log loss, Brier, ROC/PR, F1 |
| Distributional | `table_distributional.md` | CRPS, pinball, coverage, Pos.W, tail |

**Pareto frontier** (minimize RMSE, Pos.W, tail q): see `pareto_summary.md` and `runs/figures/meps_final/pareto_rmse_posw_tail.png`.

- **hybrid**: best generative RMSE/MAE (23569 ± 26)
- **dist_ft**: best generative Pos.W (439 ± 21)

Classical baselines: `runs/meps_baselines/baseline_unified_eval.json` (same split, K=200 samples).

## Artifacts

| File | Description |
|------|-------------|
| `runs/meps_final_eval/final_candidates_eval.json` | Full unified metrics |
| `runs/meps_final_eval/f1_thresholds.json` | Val F1 thresholds |
| `runs/meps_final_eval/hybrid_protocol_audit.json` | Machine-readable audit |
| `runs/meps_final_eval/final_candidates_table.md` | Main results |
| `runs/meps_final_eval/ablation_table.md` | Progressive ablation |
| `runs/meps_final_eval/final_candidates_with_baselines.md` | Generative + classical |
| `runs/meps_final_eval/pareto_summary.md` | Pareto non-dominated set |
| `runs/meps_baselines/baseline_unified_eval.json` | Unified classical baselines |

Run generative: `bash scripts/queue_meps_final_eval_gpu37.sh`  
Run baselines: `bash scripts/queue_meps_baselines_unified.sh`

# Generalized benchmark story (MEPS primary)

## Hierarchy

| Tier | Dataset | Role | Scale / outcome |
|------|---------|------|-----------------|
| **Primary** | MEPS | Dollar healthcare expenditure | Continuous, heavy tail, ~16% zeros |
| **Secondary** | NMES 1988 | Healthcare utilization (visits) | Count / semicontinuous, ~15% zeros |
| **Controlled** | Synthetic v2 | Oracle recovery, ablations | Known DGP, 9-cell pilot grid |
| **Supplementary** | Precip proxy | Sanity check only | Too easy for two-part |

## Shared protocol

All tiers use the same evaluation stack:

1. **Classical baselines** — two-part (lognormal/gamma/XGB/LGBM), tweedie, super learner; logistic stage-1 + **val calibration** (isotonic/temperature/platt).
2. **Generative** — resume → cond_residual → dist_ft; hybrid `draw_split` with `w_dist=0.4`.
3. **Metrics** — RMSE, MAE, CRPS, zero mass error, Pos.W, tail q, gate ROC-AUC / Brier.
4. **Pareto framing** — no single model wins all metrics; hybrid best RMSE/CRPS, dist_ft best tail, classical can win MAE.

## NMES loader

- `src/data/nmes.py` — TabCascade `NMES1988.csv`, 70/15/15 split, seed=42
- `load_dataset({"dataset": "nmes", ...})` in `src/data/loaders.py`
- Configs: `configs/nmes_baselines.yaml`, `configs/nmes_final_candidates.yaml`

## Synthetic generative

- Pilot grid: `configs/synthetic_generative_benchmark.yaml` (9 cells)
- `src/eval/synthetic_cell_runner.py` — aligned with MEPS `CandidateRunner` (hybrid `draw_split`, cond scale from checkpoint meta)
- Oracle metrics via `src/metrics/synthetic_oracle.py`

## Artifacts

| Artifact | Path |
|----------|------|
| MEPS tables | `runs/meps_final_eval/paper_results_index.md` |
| NMES summary | `runs/nmes_final_eval/nmes_benchmark_summary.md` |
| Synthetic JSON | `runs/synthetic_benchmark/synthetic_benchmark_with_generative.json` |
| Dataset search | `docs/SECOND_DATASET_SEARCH.md` |

## Queues

```bash
# Synthetic clean rerun (GPU)
CLEAN_RERUN=1 CUDA_VISIBLE_DEVICES=1 bash scripts/queue_synthetic_generative_benchmark.sh

# NMES baselines + generative (GPU 0 + CPU baselines)
bash scripts/queue_nmes_benchmark.sh
```

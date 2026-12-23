# Sampler equivalence audit (2026-06-05)

## Root cause: RMSE 221xx vs 235xx

**Not a CandidateRunner bug.** Unified eval used `load_dataset(cfg)` with `configs/meps_final_candidates.yaml` **missing `seed: 42`**, so `load_dataset` defaulted to **`seed=0`**.

| Data split seed | n_test | zero_rate | y_mean | cond_residual RMSE (seed 42, K=200) |
|-----------------|--------|-----------|--------|-------------------------------------|
| **0** (wrong)   | 3365   | 0.157504  | 7521   | ~22173 |
| **42** (canonical) | 3365 | 0.157801 | 7967   | ~23500 (matches branch_eval / uncertainty) |

Fix: `seed: 42` added to `configs/meps_final_candidates.yaml`; eval script now asserts test `zero_rate ≈ 0.157801`.

## Old path vs CandidateRunner (seed=42 split, eval seed=42, K=200, test)

Re-run after `seed: 42` config fix (`sampler_equivalence_audit.json`):

| Candidate | RMSE legacy | RMSE CandidateRunner | Δ |
|-----------|-------------|----------------------|---|
| resume | 23525 | 23589 | +64 |
| logstd | 23572 | 23622 | +49 |
| cond_residual | 23500 | 23608 | +108 |
| dist_ft | 23544 | 23584 | +40 |

- **p0_allclose: true** — gate + calibration identical.
- **samples_allclose: false** — back-to-back legacy vs `CandidateRunner` FM draws differ (~40–110 RMSE); likely global `torch.rand` / no per-call `Generator`.
- **branch_eval 23528** and **uncertainty 23500** match legacy path on correct split.
- Stale **unified eval JSON** still shows 22173 (seed=0 split) until pipeline re-run.

## Action

Re-run: `bash scripts/queue_meps_final_eval_gpu37.sh` after seed fix.

# NMES 1988 benchmark (secondary dataset)

MEPS remains the **primary** dollar-scale healthcare expenditure benchmark.
NMES physician visits (n≈4406, ~15% zeros) supports a **generalized** zero-inflated
story on semicontinuous healthcare utilization with the same eval protocol.

## Unified metrics (test, K=200)

| Model | Family | RMSE | MAE | CRPS | Zero err | Pos.W | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| tweedie (zero 0.298→0.043) | baseline | 5.377 | 3.686 | 2.711 | 0.0435 | 1.965 | 0.7409 |
| two part gamma (zero 0.317→0.053) | baseline | 5.555 | 3.524 | 2.677 | 0.0528 | 1.421 | 0.7794 |
| two part lognormal (zero 0.317→0.053) | baseline | 5.359 | 3.671 | 2.585 | 0.0528 | 0.453 | 0.7794 |
| two part xgb (zero 0.317→0.053) | baseline | 5.308 | 3.523 | 2.552 | 0.0528 | 0.694 | 0.7794 |
| two part lgbm (zero 0.317→0.053) | baseline | 5.304 | 3.509 | 2.532 | 0.0528 | 0.540 | 0.7794 |
| super learner cv (zero 0.317→0.053) | baseline | 5.932 | 3.696 | 3.190 | 0.0528 | 0.674 | 0.7794 |
| ZIFM resume (NMES) | generative | 5.411 | 3.645 | 2.609 | 0.0306 | 0.780 | 0.7491 |
| cond_residual (NMES) | generative | 5.417 | 3.638 | 2.593 | 0.0305 | 0.470 | 0.7399 |
| dist_ft (NMES) | generative | 5.410 | 3.656 | 2.587 | 0.0306 | 0.762 | 0.7491 |
| hybrid draw_split w=0.40 (NMES) | generative | 5.395 | 3.596 | 2.581 | 0.0305 | 0.655 | 0.7399 |

## Framing

- **hybrid**: best generative RMSE / MAE / CRPS on NMES when available
- **dist_ft**: positive distribution / tail
- **Classical two-part**: strong point baselines; gate calibration required
- **No single model dominates all metrics**

## Artifacts

- `runs/nmes_baselines/baseline_unified_eval.json`
- `runs/nmes_final_eval/final_candidates_eval.json`
- `src/data/nmes.py`

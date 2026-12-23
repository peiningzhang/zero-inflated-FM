# MEPS paper results (subset)

See **`docs/PAPER_ARTIFACT_INDEX.md`** for the full final index (MEPS + NMES + synthetic).

## Framing

- **hybrid**: best generative RMSE / MAE / CRPS
- **dist_ft**: best positive distribution / tail (Pos.W, tail q)
- **cond_residual**: strong RMSE/MAE ablation anchor
- **Classical baselines**: point-prediction; can win MAE
- **No single model dominates all metrics**

## Tables

- [runs/meps_final_eval/table_point_forecast.md](runs/meps_final_eval/table_point_forecast.md)
- [runs/meps_final_eval/table_distributional.md](runs/meps_final_eval/table_distributional.md)
- [runs/meps_final_eval/table_zero_detection.md](runs/meps_final_eval/table_zero_detection.md)
- [runs/meps_final_eval/table_external_baselines.md](runs/meps_final_eval/table_external_baselines.md)
- [runs/meps_final_eval/final_candidates_with_baselines.md](runs/meps_final_eval/final_candidates_with_baselines.md)
- [runs/meps_final_eval/pareto_summary.md](runs/meps_final_eval/pareto_summary.md)

## Figures

- [runs/figures/meps_final/pareto_rmse_posw_tail.png](runs/figures/meps_final/pareto_rmse_posw_tail.png)
- [runs/figures/meps_final/pareto_rmse_crps_posw.png](runs/figures/meps_final/pareto_rmse_crps_posw.png)

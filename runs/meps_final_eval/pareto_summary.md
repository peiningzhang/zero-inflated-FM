# MEPS Pareto frontier

**No single model dominates all metrics.**

Non-dominated (RMSE, Pos.W, tail q): **resume, cond_residual, dist_ft, hybrid**

- **hybrid**: best generative RMSE / MAE / CRPS
- **dist_ft**: best positive distribution / tail (Pos.W, tail q)
- **cond_residual**: strong RMSE/MAE ablation anchor
- **Classical two-part / XGB / LGBM / super learner**: point-prediction baselines; can achieve lower MAE

![RMSE vs Pos.W](runs/figures/meps_final/pareto_rmse_posw_tail.png)

![RMSE vs CRPS](runs/figures/meps_final/pareto_rmse_crps_posw.png)

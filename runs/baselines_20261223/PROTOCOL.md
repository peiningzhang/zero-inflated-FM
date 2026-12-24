# EMA residual flow against strong baselines on MEPS

Written before any baseline result was seen (2026-12-23).

Question: does the EMA flow beat strong tabular distributional baselines, or only the simple Empirical residual law?

Data: the same 5 folds, preprocessing and train/val/test rows as `residual_cv_20261015`.
Flow: `ema_final` from `mean_drift_20261223` (15 models, no further tuning). Empirical is also reported.

Baselines, 3 seeds (42, 1042, 2042) per fold. Each configuration is chosen per fold by validation CRPS with seed 42;
the target scale (raw y or log1p(y/2)) is part of the search. Test data select nothing.
- QRF: Meinshausen weights over all training rows, 500 trees; min leaf {10,20,40,80,160}, max_features {1/3,1}, target scale
- LGBM-Q: one LightGBM per quantile level, early stopping on validation; leaves {7,15,31}, min child {50,200}, target scale
- Treeffuser: package defaults and one more regularised setting (leaves 15, min child 100, lr 0.05), target scale
- TabPFN v2 (public weights), all training rows as context; target scale

Scoring: exact scores of the discrete or quantile-grid law; Treeffuser uses draws with the unbiased CRPS estimator.
Metrics: CRPS, Q95, Q99 (pinball), MAE of the predicted mean, predicted mean / true mean.
LGBM-Q has no information above its last level (0.999), so its mean is only approximate.

Intervals: paired bootstrap over test rows within folds and over the 3 seeds per fold, as in the drift experiment.

Decision (primary metrics Q99 and CRPS, flow minus baseline):
- CONTINUE to freMTPL2 if, against every baseline, the Q99 interval lies below 0 and the CRPS interval does not lie above 0
- otherwise STOP (or technical report): some strong baseline ties or beats the flow

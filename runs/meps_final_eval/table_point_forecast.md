# MEPS point forecast (RMSE / MAE)

Classical two-part / XGB / LGBM / super learner are **point-prediction baselines**; they can achieve lower MAE than generative models.

| Model | Family | RMSE | MAE |
|---|---|---:|---:|
| Original ZIFM resume | generative | 23623 ± 48 | 9109 ± 36 |
| ZIFM logstd | generative | 23661 ± 51 | 9100 ± 36 |
| cond_residual | generative | 23591 ± 40 | 8797 ± 33 |
| dist_ft | generative | 23626 ± 44 | 9036 ± 34 |
| hybrid draw_split w=0.40 | generative | 23569 ± 26 | 8792 ± 26 |
| tweedie | baseline | 23912 | 11362 |
| two part gamma | baseline | 24364 | 7118 |
| two part lognormal | baseline | 23975 | 9599 |
| two part xgb | baseline | 23874 | 9117 |
| two part lgbm | baseline | 23885 | 9168 |
| super learner cv | baseline | 24062 | 7375 |

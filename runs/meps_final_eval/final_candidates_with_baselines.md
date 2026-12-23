# MEPS generative + classical baselines

Same HC-243 split (seed=42). Baselines: K=200 samples from parametric predictive law.

| Model | Family | RMSE | MAE | CRPS | Pos.W | Tail q | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Original ZIFM resume | generative | 23623 | 9109 | 5808 | 692 | 1330 | 0.7737 |
| ZIFM logstd | generative | 23661 | 9100 | 5802 | 491 | 2485 | 0.7775 |
| cond_residual | generative | 23591 | 8797 | 5795 | 615 | 1909 | 0.7789 |
| dist_ft | generative | 23626 | 9036 | 5793 | 439 | 1215 | 0.7775 |
| hybrid draw_split w=0.40 | generative | 23569 | 8792 | 5781 | 513 | 2128 | 0.7789 |
| tweedie | baseline | 23912 | 11362 | 6717 | 14292 | 20872 | 0.7398 |
| two part gamma | baseline | 24364 | 7118 | 6398 | 6678 | 43931 | 0.7645 |
| two part lognormal | baseline | 23975 | 9599 | 5862 | 1627 | 11365 | 0.7645 |
| two part xgb | baseline | 23874 | 9117 | 5832 | 1342 | 8049 | 0.7645 |
| two part lgbm | baseline | 23885 | 9168 | 5835 | 1382 | 8413 | 0.7645 |
| super learner cv | baseline | 24062 | 7375 | 6279 | 1300 | 5141 | 0.7645 |

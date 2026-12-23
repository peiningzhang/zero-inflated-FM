# MEPS external baselines (calibrated zero gate)

Point-prediction baselines on HC-243 seed=42, K=200 samples. Zero gate calibrated on validation.

| Model | RMSE | MAE | CRPS | Zero err (before→after) | Brier | ROC-AUC | Cal |
|---|---:|---:|---:|---:|---:|---:|---|
| tweedie | 23912 | 11362 | 6717 | 0.5701→0.0142 | 0.1141 | 0.7398 | isotonic |
| two part gamma | 24364 | 7118 | 6398 | 0.2715→0.0131 | 0.1117 | 0.7645 | isotonic |
| two part lognormal | 23975 | 9599 | 5862 | 0.2715→0.0131 | 0.1117 | 0.7645 | isotonic |
| two part xgb | 23874 | 9117 | 5832 | 0.2715→0.0131 | 0.1117 | 0.7645 | isotonic |
| two part lgbm | 23885 | 9168 | 5835 | 0.2715→0.0131 | 0.1117 | 0.7645 | isotonic |
| super learner cv | 24062 | 7375 | 6279 | 0.2715→0.0131 | 0.1117 | 0.7645 | isotonic |

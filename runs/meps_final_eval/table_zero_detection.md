# MEPS zero / detection metrics

Baselines use val-calibrated logistic `p0` (isotonic/temperature/platt/prevalence). Before→after zero err shown for baselines where calibration applied.

| Model | Family | Log loss | Brier | ROC-AUC | PR-AUC | F1 | Zero err | SG zero |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original ZIFM resume | generative | 0.37 | 0.1106 | 0.7737 | 0.4238 | 0.439 | 0.0112 | 0.0112 |
| ZIFM logstd | generative | 0.37 | 0.1100 | 0.7775 | 0.4299 | 0.443 | 0.0103 | 0.0106 |
| cond_residual | generative | 0.37 | 0.1094 | 0.7789 | 0.4370 | 0.443 | 0.0105 | 0.0104 |
| dist_ft | generative | 0.37 | 0.1100 | 0.7775 | 0.4299 | 0.443 | 0.0103 | 0.0106 |
| hybrid draw_split w=0.40 | generative | 0.37 | 0.1094 | 0.7789 | 0.4370 | 0.443 | 0.0105 | 0.0104 |
| tweedie | baseline | 0.38 | 0.1141 | 0.7398 | 0.3747 | 0.381 | 0.5701→0.0142 | 0.0245 |
| two part gamma | baseline | 0.39 | 0.1117 | 0.7645 | 0.4034 | 0.422 | 0.2715→0.0131 | 0.0241 |
| two part lognormal | baseline | 0.39 | 0.1117 | 0.7645 | 0.4034 | 0.422 | 0.2715→0.0131 | 0.0241 |
| two part xgb | baseline | 0.39 | 0.1117 | 0.7645 | 0.4034 | 0.422 | 0.2715→0.0131 | 0.0241 |
| two part lgbm | baseline | 0.39 | 0.1117 | 0.7645 | 0.4034 | 0.422 | 0.2715→0.0131 | 0.0241 |
| super learner cv | baseline | 0.39 | 0.1117 | 0.7645 | 0.4034 | 0.422 | 0.2715→0.0131 | 0.0241 |

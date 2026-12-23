# freMTPL2 policy aggregate claim amount benchmark

Target is total `ClaimAmount` summed by `IDpol`, including zero-claim policies.
`ClaimNb` and `IDpol` are excluded from predictors; `Exposure` is retained.

| Model | Family | RMSE | MAE | CRPS | Zero err | Pos.W | Tail q | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tweedie | baseline | 2006.98 | 174.65 | 83.49 | 0.0003 | 4193.08 | 5606.38 | 0.6370 |
| two part gamma | baseline | 2005.28 | 116.22 | 82.19 | 0.0004 | 1274.02 | 6296.64 | 0.6743 |
| two part lognormal | baseline | 2005.77 | 144.58 | 82.38 | 0.0004 | 894.59 | 2198.66 | 0.6743 |
| two part xgb | baseline | 2005.34 | 140.11 | 82.27 | 0.0004 | 890.52 | 2449.32 | 0.6743 |
| two part lgbm | baseline | 2005.37 | 140.90 | 82.28 | 0.0004 | 890.76 | 2397.55 | 0.6743 |
| super learner cv | baseline | 2005.92 | 100.54 | 82.67 | 0.0004 | 864.53 | 2979.90 | 0.6743 |
| ZIFM resume (freMTPL2) | generative | 24230.29 | 623.11 | 84.38 | 0.0003 | 13102.64 | 4703.63 | 0.7037 |
| cond_residual (freMTPL2) | generative | 2127.25 | 148.90 | 81.95 | 0.0003 | 683.50 | 1957.63 | 0.7046 |
| dist_ft (freMTPL2) | generative | 3552.73 | 220.25 | 82.35 | 0.0003 | 2053.57 | 651.25 | 0.7037 |
| hybrid draw_split w=0.40 (freMTPL2 transfer) | generative | 2904.65 | 184.44 | 82.13 | 0.0003 | 1297.70 | 1513.17 | 0.7046 |

## Protocol

- Split: 70/15/15, seed 42.
- Main evaluation: K=200 conditional draws.
- Hybrid w=0.40 is transferred from MEPS for this first benchmark; it is not selected on freMTPL2 test data.

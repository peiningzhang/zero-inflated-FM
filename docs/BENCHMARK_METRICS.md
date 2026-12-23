# Benchmark metrics protocol

Unified metrics for MEPS, precip, and synthetic benchmarks.

## Point forecast

| Metric | Definition |
|--------|------------|
| RMSE | `sqrt(mean((E[Y|X] - y)^2))` with `E[Y|X]` = sample mean (K draws) |
| MAE | `mean(|E[Y|X] - y|)` |

## Zero / detection (gate `p0(x)`)

| Metric | Definition |
|--------|------------|
| Zero log loss | Bernoulli NLL for label `1[y==0]` |
| Brier | `mean((p0 - 1[y==0])^2)` |
| ROC-AUC / PR-AUC | sklearn on validation-selected F1 threshold grid |
| F1 | At threshold fit on **validation only** |
| Zero err | `|mean(p0) - mean(1[y==0])|` |

Generative models use learned gate `p0`. Classical two-part baselines use logistic `P(Y=0)`.

## Distributional

| Metric | Definition |
|--------|------------|
| Sample CRPS | `E|X-y| - 0.5 E|X-X'|` from K empirical draws |
| Pinball qα | Mean pinball loss at sample quantile qα |
| Coverage 80/90 | Fraction of y in central sample interval |
| Pos.W | Wasserstein on positive-only pooled samples |
| Pos.KS | KS statistic on positive support |
| Tail q | Mean abs error on positive quantiles q90/q95/q99 |
| Tail-weighted CRPS | CRPS on top-decile y units |
| Top-decile CRPS | CRPS on y ≥ 90th percentile |

## Sampling protocol

- **Generative (ZIFM)**: K=200, multi-seed eval on test.
- **Classical baselines**: K=200 from explicit predictive law (Bernoulli zero × positive parametric draw).
- **Tweedie**: plug-in Gaussian noise around point prediction for sampling.

## Pareto reporting

No single model dominates. Report non-dominated set on `(RMSE, Pos.W, Tail q)`:

- **hybrid**: best generative RMSE/MAE
- **dist_ft**: best Pos.W / tail quantile error

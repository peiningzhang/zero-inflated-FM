# Mean drift of the residual flow on MEPS: overfitting or not?

Written before any run (2026-12-23).

Question: the 15 cross-fitted MEPS flows of 2026-10-15 predict 0.89-1.54 times the true test mean.
Is this ordinary overfitting that validation loss detects and early stopping or EMA removes?

Design: replay the training of all 15 models (5 folds x 3 seeds) with the same seeds and config.
Weights are snapshotted after every epoch; nothing is evaluated during training, so RNG use is unchanged.
The replayed final weights must equal the October checkpoint. Gate, calibration and mu/sigma heads are fixed.

Flow variants, all fixed in advance:
- `final`: raw weights, epoch 120 (October protocol)
- `best`: raw weights at the epoch with the lowest validation CFM loss
- `ema_final`: EMA weights (decay 0.999 per step, warm-up min(0.999,(1+n)/(10+n))), epoch 120
- `ema_best`: EMA weights at the lowest validation CFM loss
Reference: Empirical residual sampling. Test data select nothing.

Evaluation: the source is one-dimensional, so each conditional law is evaluated on a fixed grid of
normal quantiles plus the exact gate mass. No Monte Carlo noise. Checked against the October K=1000 draws.

Drift measure: predicted mean / Empirical's predicted mean, per model (the true mean cancels).
Seed SD: SD of log(drift measure) across the 3 training seeds within a fold, pooled over folds.

Decision for `best` and `ema_best`:
- drift removed: seed SD <= 0.05 and all 15 models within 10% of Empirical -> ordinary overfitting; recommend stopping
- drift persists: seed SD >= 0.10, or 3 or more models more than 20% off -> the problem is real
- otherwise: inconclusive
Secondary: CRPS, Q99 pinball and MAE against Empirical.

## Amendment after the pilot (fold 3, seed 1042), before the other 14 models
The first evaluator used 1000 equal-probability midpoints and truncated the extreme tail: means were 3.9% (Flow)
and 1.2% (Empirical) below the October draws. Replaced by a density-weighted grid of 401 source points on
[-5.5, 5.5] (161 for epoch curves) and by all training residuals for Empirical. Variants and decision thresholds unchanged.

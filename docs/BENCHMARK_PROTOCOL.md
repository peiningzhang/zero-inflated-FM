# Multi-dataset benchmark protocol

## MEPS HC-243 (primary)

- Outcome: `TOTEXP22`
- Split: 70/15/15 random, **seed=42**
- Test zero rate check: ≈ 0.157801
- See [`MEPS_HYBRID_EVAL_PROTOCOL.md`](MEPS_HYBRID_EVAL_PROTOCOL.md)

## Precip proxy (secondary real)

- Source: `data/precip/daily-min-temperatures.csv`
- Target: zero-inflated rainfall **proxy** from temperature drops (not gauge precipitation)
- Features: lagged temps + sin/cos day-of-year
- Split: 70/15/15, seed=42
- Candidates: `precip_zifm`, `precip_vanilla_cfm`, classical baselines
- Protocol: K=200, 3 eval seeds

## Synthetic (oracle recovery)

DGP (`generate_synthetic_v2`):

- x-dependent zero: logistic on `x[:,0:2]` × `zero_rate_scale`
- x-dependent positive mean: `0.5 + 0.3 * x[:,2]`
- x-dependent variance: `tail_heaviness` or `tail_heaviness + 0.15*x[:,3]`
- Positive family: lognormal | gamma | tweedie

Grid: `pos_family × tail_heaviness × sigma_x_dependent` (24 cells default).

Oracle metrics in `src/metrics/synthetic_oracle.py`.

## Classical baselines (all real datasets)

Implemented in `src/baselines/meps_models.py`:

- two_part_gamma, two_part_lognormal
- tweedie
- two_part_xgb, two_part_lgbm (if available)
- super_learner_cv (3-fold CV weighted ensemble)

Literature Zhao et al. R repro (`external/twostageSL/`) uses 2016→2017 panel — citation only, not comparable split.

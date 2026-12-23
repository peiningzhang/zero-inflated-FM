# Frozen residual-generator validation

Authorized and started: 2026-10-09. No new flow training.

## Question

Does the existing conditional residual flow add value beyond a Gaussian or empirical residual distribution with the same frozen gate and moment head?

## Fixed protocol

- MEPS and freMTPL2, repository seed-42 train/validation/test loaders.
- Frozen `runs/branches/cond_residual_{dataset}/checkpoint.pt` and its gate calibration.
- Positive training rows only fit residual `r=(log1p(y/c)-mu(x))/sigma(x)`.
- Gaussian: train residual mean and MLE standard deviation.
- Empirical: IID draws from all observed positive training residuals.
- Flow: original velocity network, 50 Euler steps.
- All three invert with the checkpoint's scale and inference residual scale, and clamp negative reconstructed amounts to zero exactly as the original sampler does.
- Same Bernoulli uniforms and source Gaussian noise across methods. Empirical sampling uses the normal CDF of the source to index the sorted empirical residuals.
- K=200; test sampling seeds 42, 142, 242, 342, 442. Validation seed 42 is a diagnostic; it selects no model, parameter, or checkpoint.

## Outcomes

- Main: full conditional CRPS and Q90/Q95/Q99 pinball.
- Secondary: RMSE/MAE and pooled positive W1/tail-quantile error.
- Positive-component diagnostic: bypass gate and score the positive generator on observed-positive rows, with the same support handling. These are distinct from quantiles of the full zero-inflated distribution.
- Save per-observation scores and mean predictions for all methods, plus calibration probabilities and observed targets.
- Five seeds measure Monte Carlo variability of frozen models, not independent training variability.

## Verification

- Native sampler parity on 16 rows before full evaluation: maximum absolute difference must be exactly zero.
- Sorted O(K log K) empirical CRPS checked against the repository's O(K squared) formula on a small subset for each split/seed.
- SHA256 checkpoint/config/calibration/source hashes and split-array hashes in manifests; check checkpoint hash again at completion.
- Flow's final metrics compared with the historical canonical CR results; new baselines are not substituted into old tables.

## Execution and artifacts

Remote experiment directory: `/shared/healthinfolab/phz24002/Zero-inflated-FM/runs/residual_validation_20261009`.

MEPS runs on gpu39 GPU1; freMTPL2 runs on gpu35 GPU0, using already active user allocations. Each dataset has its own manifest, train residuals, validation JSON, five test JSON files, per-row NPZ files, and summary.

Local script: `run_residual_validation.py`. Local dataset subdirectories contain downloaded results. The report will use all five seeds after both datasets finish; no decision is based on a partial run.

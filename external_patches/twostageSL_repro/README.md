# twostageSL reproduction (Zhao et al., Health Economics 2022)

Paper: [A two-stage super learner for healthcare expenditures](https://pmc.ncbi.nlm.nih.gov/articles/PMC9683480/)  
R package: [wuziyueemory/twostageSL](https://github.com/wuziyueemory/twostageSL)  
Paper analysis code + MEPS CSVs: [wuziyueemory/Two-stage-SuperLearner](https://github.com/wuziyueemory/Two-stage-SuperLearner) (cloned under `../paper_analysis/`).

## Layout

| Path | Role |
|------|------|
| `../` | Installable R package (`twostageSL`) |
| `../paper_analysis/MEPS data analysis/` | Paper MEPS scripts, `train.csv` (2016, n=10,925), `test.csv` (2017, n=10,815) |
| `install_deps.R` | Optional CRAN installs (prefer conda; see below) |
| `run_synthetic_smoke.R` | Small simulated demo (package README) |
| `run_meps_paper.R` | MEPS 2016→2017 temporal split (paper Table 3 style) |
| `run_twostageSL.sh` | HPC wrapper |

## Environment (this workspace)

R and dependencies are installed in the existing conda env `tabcascade`:

```bash
export PATH="/shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin:$PATH"
cd /shared/healthinfolab/phz24002/Zero-inflated-FM/external/twostageSL
R CMD INSTALL .   # once, after conda deps
```

Conda packages already added for reproduction:

`r-superlearner`, `r-glmnet`, `r-earth`, `r-randomforest`, `r-gbm`, `r-flexsurv`, `r-quadprog`, `r-pscl`, `r-vgam`, `r-cplm`, `r-quantreg`, `r-sandwich`, `r-moments`, `r-e1071`, `r-caret`, `r-mgcv`, `r-rdpack`

## Quick checks

```bash
# 1) Package smoke test (~1 min)
Rscript repro/run_synthetic_smoke.R

# 2) MEPS smoke (tiny library, V=2; few minutes)
Rscript repro/run_meps_paper.R --quick

# 3) Full paper MEPS run (heavy; hours on CPU; same libs as MEPS.R)
Rscript repro/run_meps_paper.R
```

Outputs go to `repro/runs/<timestamp>/metrics.json` and `coef.csv`.

## Paper setup (MEPS)

- **Train:** MEPS 2016, adults, complete cases → `train.csv` (10,925 rows)  
- **Test:** same individuals, MEPS 2017 → `test.csv` (10,815 rows)  
- **Outcome:** `TOTEXP` (total annual expenditure)  
- **Covariates:** 14 features (demographics, conditions, insurance dummies) — see CSV header  
- **Metrics:** MSE, MAE, R² on test dollars; stage-1 AUC optional (`--stage1-auc`)

The full analysis uses the paper’s `Estimators.R` wrappers (`SL.logOLS.smear`, `SL.rf.caret1`, …) and either:

- `--engine paper` (default): sources `paper_analysis/MEPS data analysis/twostageSL.R` — closest to the manuscript code path  
- `--engine package`: uses installed `twostageSL` with renamed stage-2 learners (`SL.smearglm`, `SL.flexsurv.gengamma`, …)

## Relation to Zero-inflated-FM

Our Python baseline `super_learner` in `src/baselines/meps_models.py` is a lightweight two-part ensemble on **HC-243 (2022)** with a random split. This folder reproduces the **published** two-stage super learner on **2016→2017** for literature comparison; see `docs/LITERATURE_MEPS.md`.

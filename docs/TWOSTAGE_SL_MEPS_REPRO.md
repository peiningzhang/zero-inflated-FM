# Two-stage Super Learner — MEPS reproduction (Zhao et al. 2022)

Local reproduction of the published two-stage super learner on MEPS 2016→2017, using the authors' R code and preprocessed CSVs.

**Paper:** Zhao et al., *A two-stage super learner for healthcare expenditures*, Health Economics, 2022.  
[PMC9683480](https://pmc.ncbi.nlm.nih.gov/articles/PMC9683480/)

**Code / data:**

| Component | Path |
|-----------|------|
| R package | `external/twostageSL/` — [wuziyueemory/twostageSL](https://github.com/wuziyueemory/twostageSL) |
| Paper analysis + CSVs | `external/twostageSL/paper_analysis/MEPS data analysis/` — [Two-stage-SuperLearner](https://github.com/wuziyueemory/Two-stage-SuperLearner) |
| Run scripts | `external/twostageSL/repro/` |
| Full-run artifacts | `external/twostageSL/repro/runs/20260605_174633/` |
| Log | `external/twostageSL/repro/queue_logs/meps_full_nohup.out` |

**Run host:** `gpu28` (CPU; ~3.4 h wall time).  
**Completed:** 2026-06-05.

---

## Experimental setup

| Item | Value |
|------|-------|
| Train | MEPS **2016**, adults, complete cases — `train.csv`, **n = 10,925** |
| Test | Same individuals, MEPS **2017** — `test.csv`, **n = 10,815** |
| Outcome | `TOTEXP` (total annual healthcare expenditure, dollars) |
| Covariates | 19 predictors (14 feature groups: demographics, conditions, insurance dummies) |
| Zero fraction (train / test) | **17.83%** / **19.56%** |
| Engine | `--engine paper` (sources `paper_analysis/.../twostageSL.R` + `Estimators.R`) |
| Outer CV folds | **V = 2** (matches paper `MEPS.R`) |

### Algorithm library (full run)

**Stage 1** (P(Y > 0)): `SL.glm`, `SL.rf.caret1`, `SL.glmnet`

**Stage 2** (E[Y \| Y > 0]): `SL.logOLS.smear`, `SL.gammaLogGLM`, `SL.gammaIdentityGLM`, `SL.manningGLM`, `SL.gengamma`, `SL.coxph`, `SL.wangZhou`, `SL.gilleskie`, `SL.rf.caret1`, `SL.glmnet`

**One-stage library:** `SL.mean`, `SL.lm`, `SL.zip`, `SL.zinb`, `SL.tobit`, `SL.tweedie`, `SL.rf.caret1`, `SL.glmnet`

Total candidates: 30 two-stage pairs + 8 single learners (+ derived one-stage / discrete SL).

**Command:**

```bash
export PATH="/shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin:$PATH"
cd external/twostageSL
Rscript repro/run_meps_paper.R --engine paper --stage1-auc
```

---

## Main results (test set, dollars)

| Method | MSE | RMSE | MAE | R² |
|--------|-----|------|-----|-----|
| **Two-stage Super Learner** | 226,176,408 | 15,039 | 6,290 | **0.116** |
| One-stage Super Learner | 222,067,950 | 14,903 | 6,022 | — |
| Discrete Super Learner | 225,714,528 | 15,024 | — | — |

**Stage-1 AUC proxy** (any expenditure vs zero, from first library column on test): **0.817**

**Wall time:** 12,188 s (~3 h 23 min).

### Comparison to Zhao et al. (reported)

| Metric | Paper (approx.) | This reproduction |
|--------|-----------------|-------------------|
| Train / test n | 10,925 / 10,815 | 10,925 / 10,815 |
| Test zero % | ~19.6% | 19.56% |
| Stage-1 AUC | ~**0.83** | **0.817** |
| Best method on test MSE | Two-stage SL lowest | **One-stage SL** lowest in this run |

This run recovers the **cohort size, split, and stage-1 discrimination** reasonably well. Test **MSE ranking differs** from the paper (here one-stage SL beats two-stage SL by ~1.8% MSE). Likely contributors: R/package version drift, 25 algorithm warnings during fitting, outer **V = 2** (paper also uses nested-CV / Huber variants in the journal version), and minor environment differences. Treat these numbers as a **local baseline anchor**, not a bit-for-bit replication of Table 3.

---

## Two-stage SL ensemble weights (non-zero)

| Algorithm pair | Coef |
|----------------|------|
| S1: SL.glm + S2: SL.coxph | 0.329 |
| S1: SL.glmnet + S2: SL.logOLS.smear | 0.199 |
| S1: SL.glm + S2: SL.glmnet | 0.156 |
| S1: SL.rf.caret1 + S2: SL.rf.caret1 | 0.134 |
| S1: SL.glm + S2: SL.gammaLogGLM | 0.128 |
| S1: SL.glmnet + S2: SL.gilleskie | 0.052 |
| S1: SL.rf.caret1 + S2: SL.logOLS.smear | 0.002 |

All eight one-stage single learners received **zero** weight in the convex combination.

Full coefficient table: `external/twostageSL/repro/runs/20260605_174633/coef.csv`.

---

## Quick smoke run (reference only)

A reduced library (`--quick`, ~3 min) was used earlier for pipeline validation:

| Method | MSE | RMSE | MAE | R² |
|--------|-----|------|-----|-----|
| Two-stage SL | 225,538,516 | 15,018 | 6,139 | 0.118 |

Artifacts: `external/twostageSL/repro/runs/20260604_021423/`. Not comparable to the full library above.

---

## Relation to this workspace (HC-243 / 2022)

| Setting | MEPS years | Split | Best RMSE (approx.) |
|---------|------------|-------|---------------------|
| **This reproduction** | 2016 → 2017 | Temporal panel | ~15,039 (two-stage SL) |
| **Python baselines** (`runs/meps_baselines/`) | 2022 HC-243 | Random 70/15/15 | Tweedie **23,610**; lightweight `super_learner` **23,869** |
| **ZIFM generative** (`RESULTS.md`) | 2022 HC-243 | Same random split | Calibrated K=200 mean RMSE **23,563** |

Years, covariates, and evaluation goals differ: Zhao et al. is **pure prediction** on a temporal panel; this project adds **conditional generative** metrics (zero calibration, multi-sample RMSE, tail Wasserstein). Do not rank RMSE across rows without caveats.

---

## How to re-run

```bash
# Full paper library (hours on CPU)
ssh gpu28 'cd /shared/healthinfolab/phz24002/Zero-inflated-FM && \
  nohup bash scripts/queue_twostageSL_meps_gpu28.sh \
  >> external/twostageSL/repro/queue_logs/meps_full_nohup.out 2>&1 &'

# Or interactively
export PATH="/shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin:$PATH"
cd external/twostageSL
bash repro/run_twostageSL.sh meps-full
```

See also `external/twostageSL/repro/README.md` and `docs/LITERATURE_MEPS.md`.

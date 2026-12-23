# MEPS healthcare expenditure — SOTA literature table

Structured references for the **baseline / related-work** section.  
Outcome names follow each paper; dollar amounts are unless noted.

## Master table

| Work | MEPS years / cohort | Outcome | n (approx.) | Split | Metrics reported | Best method / result |
|------|---------------------|---------|-------------|-------|------------------|----------------------|
| **Zhao et al. (two-stage super learner)** — *Health Economics* 2022; [PMC9683480](https://pmc.ncbi.nlm.nih.gov/articles/PMC9683480/) | 2016 train → 2017 test (same individuals) | Total annual healthcare expenditure (adults) | 10,925 / 10,815 | Temporal panel | MSE, relative MSE, R², MAE; stage-1 AUC | **Two-stage super learner** (lowest test MSE vs one-stage SL & singles); best singles ~ RF; stage-1 AUC ≈ **0.83** |
| **Wu et al. (medRxiv 2021)** — preprint of above | 2016–2017 MEPS | Total expenditure | Same as above | 2016→2017 | MSE, R² | Two-stage super learner vs Tweedie, ZIP, ZINB, Tobit, RF, glmnet |
| **Biecek et al. (XAI Stories Ch.7)** — [link](https://pbiecek.github.io/xai_stories/story-meps-healthcare-expenditures-of-individuals.html) | **2015** MEPS via IBM AIX360 bundle | Total expenditure (**log base 3** transform) | 18,350 | Fixed train/val/test (repo splits) | RMSE, MAE, R² | **XGBoost** test RMSE **2.17**, MAE **1.61**, R² **0.37** (on log₃ scale); RR/ANN slightly worse |
| **Illinois prediction challenge** — [GitHub](https://github.com/katesiying/prediction-challenge) | **2013–2016** IPUMS MEPS | `exptot` total medical expenditure | Multi-year panel | **75% / 25%** by patient (`mepsid`), both years same fold | **MSE** | Course challenge; tree/ML ensembles (student submissions) |
| **Incerti (blog)** — [two-part MEPS demo](https://devinincerti.com/2015/09/11/twopart.html) | **2012** MEPS consolidated | `totexp12` total expenditure | Full 2012 PUF | In-sample fit demo | **RMSE** | **Gamma GLM** (log link) ≈ **Log OLS**; better than level OLS |
| **U Minnesota thesis (Tweedie vs TPM)** — conservancy.umn.edu | **2003** MEPS panels 7–8 | Outpatient expenditure (subset) | 2,000 (ages 18–65) | Not fully specified | **MAPE, MAE** | **Lasso Tweedie GLM** best MAPE (**1.50** vs TPM 1.75); TPM best MAE (1229 vs 1264) |
| **Shrestha et al. / Rose (cited in super learner)** | Various MEPS years | Total / plan costs | Varies | CV / holdout | MSE, prediction error | Penalized regression, ensemble SL |
| **Manning & Mullahy (2001)** — methodological | MEPS & others (review) | Healthcare spending | — | — | RMSE, smearing bias | Two-part, Duan smearing, GLM family comparison |
| **Jones (2010)** — review | MEPS applications | Expenditure | — | — | MAE, RMSE | Hurdle / two-part / Tweedie guidance |
| **This workspace (HC-243)** | **2022** MEPS | `TOTEXP22` | 22,431 | 70 / 15 / 15 random | RMSE, MAE, MAPE + generative metrics | Predict: **Tweedie RMSE 23610**; Gen: **ZIFM** zero-mass err **0.0006** |

## Method families (how to cite in baselines)

| Family | Typical MEPS use | Strength | Weakness |
|--------|------------------|----------|----------|
| **Two-part / hurdle** | P(Y>0) logit + Gamma/log-OLS on Y+ | Interpretable stages; strong MAE/MAPE | Two-stage uncertainty; separate tuning |
| **Tweedie GLM** | Single GLM, power p∈(1,2) | One-step; good RMSE on totals | Less interpretable zero vs positive |
| **Tobit / ZIP / ZINB** | Full distribution with point mass | Theoretically unified | Often beaten by two-part/Tweedie on RMSE |
| **XGBoost / RF / GBM** | Nonlinear on log(Y) or Y | Flexible; strong on transformed targets | Needs careful transform/back-transform |
| **Super learner (1- or 2-stage)** | Ensemble over above | Lowest MSE in Zhao et al. | Heavy compute; less transparent |

## Split conventions (for our write-up)

1. **Random person-level** (our HC-243, Illinois challenge): random 70–80% train; keep all years of a person in one fold when panel IDs exist.
2. **Temporal panel** (Zhao et al.): train year t, test year t+1 on same individuals — tests portability.
3. **Fixed benchmark split** (XAI Stories): reproducible indices published with code.

## Metrics mapping

| Paper metric | Our implementation |
|--------------|-------------------|
| MSE / RMSE on dollars | `run_meps_baselines.py`, `prediction_metrics.json`, multi-sample `mean_rmse` |
| MAE | baselines JSON, multi-sample `mean_mae` |
| MAPE | baselines (on Y>0 subset in our code) |
| R² | not yet logged (easy add to baselines) |
| Zero calibration | ZIFM `gate_brier`, `zero_mass_error_per_unit`, multi-sample K-draws |
| Positive tail | `positive_wasserstein`, `positive_tail_quantile_error` |

## Key citations (BibTeX-friendly)

```text
Zhao et al., Two-stage super learner for healthcare expenditures, Health Economics, 2022.
Biecek et al., XAI Stories — MEPS chapter, 2019+ (online).
Manning WG, Mullahy J., Estimating log models: to transform or not to transform?, J Health Econ, 2001.
Jones AM., Applied health econometrics, 2010.
Mullahy J., Much ado about two: reconsidering transformation and two-part models, J Health Econ, 1998.
```

## Local reproduction (two-stage SL)

Paper code and MEPS 2016/2017 CSVs are vendored under:

`external/twostageSL/` ([package](https://github.com/wuziyueemory/twostageSL)) + `external/twostageSL/paper_analysis/` ([analysis repo](https://github.com/wuziyueemory/Two-stage-SuperLearner)).

```bash
export PATH="/shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin:$PATH"
cd external/twostageSL
bash repro/run_twostageSL.sh meps-quick   # or meps-full
```

See `external/twostageSL/repro/README.md` and **`docs/TWOSTAGE_SL_MEPS_REPRO.md`** (full MEPS 2016→2017 run, 2026-06-05).

## Notes for baseline section draft

- Compare **prediction** baselines (Tweedie, two-part, XGB) on **same HC-243 split** as our generative model.
- **This workspace (unified baselines):** Python CV two-stage super learner (`super_learner_cv` in `src/baselines/meps_models.py`) on HC-243 seed=42; Zhao et al. R repro (`external/twostageSL/repro/`) remains literature-only (2016→2017 panel).
- Cite Zhao et al. for **strongest published MEPS predictor** (two-stage SL, temporal 2016→2017).
- Cite XAI Stories for **MEPS + XGB + interpretability** benchmark on 2015 cohort (different scale due to log₃).
- Emphasize our contribution is **conditional generative** evaluation (multi-sample mean/quantiles/zero calibration), not only RMSE.

# Paper-ready experimental findings

Numbers from final tables (`docs/PAPER_ARTIFACT_INDEX.md`). **No single model dominates all metrics.**

---

## MEPS (primary)

- **Setting:** HC-243 expenditure, split seed **42**, test zero rate **0.157801**, K=**200** samples, 5 eval seeds [42, 142, 242, 342, 442].
- **Best generative point forecast:** **hybrid** (draw_split, w=0.40) — RMSE **23569 ± 26**, MAE **8792 ± 26**; ties best generative CRPS **5780.55 ± 9.01**.
- **Best generative tail / positive law:** **dist_ft** — Pos.W **439 ± 21**, tail-q error **1215 ± 222**; CRPS **5792.94 ± 10.19** (near hybrid).
- **Strong ablation anchor:** **cond_residual** — RMSE **23591 ± 40**, MAE **8797 ± 33**; competitive with hybrid on RMSE/MAE.
- **Classical point baselines can win MAE:** **two_part_gamma** MAE **7118** (vs hybrid **8792**); **super_learner_cv** MAE **7375**; but generative models win or match on CRPS and calibrated zero mass.
- **Zero detection:** Generative gate zero err **~0.0103–0.0112**, ROC-AUC **~0.78**; calibrated classical baselines reach **~0.0131** zero err (from **0.2715** before calibration) with ROC-AUC **~0.76**.

## NMES (secondary — generalized healthcare utilization)

- **Setting:** NMES 1988 physician visits, split seed **42**, test zero rate **0.140696**, same K / multi-seed protocol as MEPS.
- **Classical wins point metrics:** **two_part_lgbm** — RMSE **5.304**, MAE **3.509** (best among all models on MAE/RMSE).
- **Generative hybrid:** RMSE **5.395**, MAE **3.596**, CRPS **2.581**, zero err **0.0305** — best generative CRPS, near-best zero mass among generative runs.
- **Gate calibration on baselines:** zero err **0.317 → 0.053** (two-part family); generative **~0.031** without separate logistic stage.
- **Interpretation:** Same protocol transfers to a second semicontinuous healthcare outcome; classical ensembles remain strong on point error at smaller scale.

## Synthetic benchmark (controlled DGP)

- **Setting:** 9-cell pilot (zero-rate scale × {lognormal, gamma, tweedie}), data seed **42**, clean rerun with MEPS-aligned hybrid (**draw_split**); hybrid Pos.W on z0.75/lognormal **0.262** (confirms new runner, not legacy convex blend).
- **Mean test RMSE across cells:** two_part_lognormal **1.887 ± 0.552**; generative **hybrid 1.899**, **cond_residual 1.900**, **dist_ft 1.907** — classical and generative are close on average RMSE.
- **Oracle recovery:** **cond_residual** achieves lowest Pos.W in many cells (e.g. **0.242** on z0.75/lognormal vs two_part_lognormal **0.438**); generative models improve tail/positive structure vs tweedie in several cells.
- **Role in paper:** Supports that gains are not MEPS-specific artifacts; DGP known for ablation.

## Zero gate calibration

- **Problem:** Shared logistic stage-1 with `class_weight=balanced` over-predicts zeros on real data (MEPS pooled p0 **~0.43** vs true **~0.16** → zero err **~0.27**).
- **Fix:** Val-fit isotonic / temperature / Platt / prevalence on baseline logits; generative models use val isotonic on gate logits.
- **MEPS after calibration:** two-part zero err **0.2715 → 0.0131**; tweedie **0.5701 → 0.0142**; Brier **~0.19 → ~0.11**; ROC-AUC unchanged (**~0.76–0.77**).
- **NMES after calibration:** two-part zero err **0.317 → 0.053**; generative **~0.031** without separate logistic recalibration on the same scale.

## Pareto tradeoff

- **MEPS non-dominated set** (RMSE, Pos.W, tail q): **resume, cond_residual, dist_ft, hybrid** — different models lead on different axes.
- **hybrid:** best generative **RMSE / MAE / CRPS** on MEPS.
- **dist_ft:** best **positive distribution / tail** (Pos.W, tail quantile error).
- **cond_residual:** strong **RMSE/MAE** ablation without full distributional FT.
- **Classical two-part / XGB / LGBM / super learner:** can achieve **lower MAE**; worse CRPS and tail metrics than best generative models.
- **NMES repeats the pattern:** LGBM wins RMSE/MAE; hybrid wins generative CRPS — **no universal winner**.

## Limitations

- **NMES** is count/visits, not dollar spend; scale and tail differ from MEPS — external validity is utilization-shaped, not expenditure-shaped.
- **Synthetic pilot** is 9 cells only; full 54-cell grid deferred.
- **Precip proxy** supplementary benchmark is too easy for two-part models (not used as evidence).
- **Hybrid w=0.40** fixed on NMES/synthetic; MEPS hybrid w selected via validation grid (`hybrid_calibration.json`) — protocols differ slightly by design.
- **Computational cost:** Generative sampling K=200 × 5 seeds; dist_ft best tail at higher NFE per draw than hybrid on MEPS.
- **Calibration** improves pooled zero mass, not necessarily per-unit Bernoulli sample frequency for all metrics.

---

*Artifact paths: `docs/PAPER_ARTIFACT_INDEX.md`. Audit log: `runs/final_audit_report.json`.*

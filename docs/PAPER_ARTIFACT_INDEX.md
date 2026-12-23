# Paper artifact index (final)

Audited: 2026-06-10 05:12 UTC

## Split / seed contract

| Dataset | Split seed | Test zero rate (expected) | Status |
|---------|------------|---------------------------|--------|
| MEPS | 42 | 0.157801 (0.157801) | OK |
| NMES | 42 | 0.140696 (0.140696) | OK |

**Do not cite** tables produced with MEPS `seed=0` split (RMSE ~221xx). See `runs/meps_final_eval/sampler_equivalence_report.md` (diagnostic only).

## Primary — MEPS (HC-243, seed=42)

| Artifact | Path | Use in paper |
|----------|------|--------------|
| Point forecast | `runs/meps_final_eval/table_point_forecast.md` | RMSE / MAE |
| Distributional / tail | `runs/meps_final_eval/table_distributional.md` | CRPS, Pos.W, tail |
| Zero detection | `runs/meps_final_eval/table_zero_detection.md` | Gate metrics + calibrated baselines |
| External baselines | `runs/meps_final_eval/table_external_baselines.md` | Classical-only |
| Combined | `runs/meps_final_eval/final_candidates_with_baselines.md` | Full comparison |
| Summary table | `runs/meps_final_eval/final_candidates_table.md` | Main generative table |
| Pareto prose | `runs/meps_final_eval/pareto_summary.md` | Tradeoff framing |
| Pareto RMSE–Pos.W–tail | `runs/figures/meps_final/pareto_rmse_posw_tail.png` | Figure |
| Pareto RMSE–CRPS–Pos.W | `runs/figures/meps_final/pareto_rmse_crps_posw.png` | Figure |
| JSON (generative) | `runs/meps_final_eval/final_candidates_eval.json` | Repro / numbers |
| JSON (baselines) | `runs/meps_baselines/baseline_unified_eval.json` | Calibrated baselines |

## Secondary — NMES 1988 visits (seed=42)

| Artifact | Path | Use in paper |
|----------|------|--------------|
| Summary table | `runs/nmes_final_eval/nmes_benchmark_summary.md` | Secondary dataset |
| JSON (generative) | `runs/nmes_final_eval/final_candidates_eval.json` | Repro |
| JSON (baselines) | `runs/nmes_baselines/baseline_unified_eval.json` | Calibrated baselines |

## Controlled — Synthetic pilot (9 cells, seed=42, clean rerun)

| Artifact | Path | Use in paper |
|----------|------|--------------|
| Full JSON | `runs/synthetic_benchmark/synthetic_benchmark_with_generative.json` | Oracle recovery |
| Summary | `runs/synthetic_benchmark/summary_generative_table.md` | Per-cell table |
| Heatmap | `runs/figures/synthetic/recovery_classical_vs_generative.png` | Figure |

Synthetic audit: 9 cells, hybrid Pos.W (z0.75 lognormal)=0.26208200265879245, ok=True

## Narrative

- Findings draft: `docs/PAPER_EXPERIMENTAL_FINDINGS.md`
- Generalized story: `docs/GENERALIZED_BENCHMARK_STORY.md`

## Supplementary only (do not headline)

- `runs/precip_benchmark/` — too easy for two-part
- `runs/meps_final_eval/sampler_equivalence_report.md` — seed=0 diagnostic
- TabCascade `runs/tabcascade/` — different protocol (seed=0)

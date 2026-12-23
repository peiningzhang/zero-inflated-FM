#!/usr/bin/env python3
"""Build main, tiered, ablation, and baseline-combined markdown tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.viz.meps_pareto import (
    compute_pareto_frontier,
    plot_pareto_rmse_crps_posw,
    plot_pareto_rmse_posw_tail,
)

ABLATION_ORDER = ["resume", "logstd", "cond_residual", "dist_ft", "hybrid"]

MAIN_COLS = [
    ("mean_rmse", "RMSE"),
    ("mean_mae", "MAE"),
    ("gate_roc_auc", "ROC-AUC"),
    ("gate_pr_auc", "PR-AUC"),
    ("gate_brier", "Brier"),
    ("gate_f1", "F1"),
    ("zero_mass_error_pooled", "Zero err"),
    ("subgroup_zero_mass_error", "SG zero"),
    ("positive_ks", "Pos KS"),
    ("positive_wasserstein", "Pos.W"),
    ("positive_tail_quantile_error", "Tail q"),
    ("pos_q90_err", "q90"),
    ("pos_q95_err", "q95"),
    ("pos_q99_err", "q99"),
    ("sample_crps", "CRPS"),
    ("pinball_q90", "Pin q90"),
    ("coverage_90", "Cov90"),
    ("sampling_sec", "Time(s)"),
    ("nfe_per_draw", "NFE/draw"),
]

POINT_COLS = [("mean_rmse", "RMSE"), ("mean_mae", "MAE")]
ZERO_COLS = [
    ("zero_log_loss", "Log loss"),
    ("gate_brier", "Brier"),
    ("gate_roc_auc", "ROC-AUC"),
    ("gate_pr_auc", "PR-AUC"),
    ("gate_f1", "F1"),
    ("zero_mass_error_pooled", "Zero err"),
]
DIST_COLS = [
    ("sample_crps", "CRPS"),
    ("pinball_q50", "Pin q50"),
    ("pinball_q90", "Pin q90"),
    ("pinball_q95", "Pin q95"),
    ("pinball_q99", "Pin q99"),
    ("coverage_80", "Cov80"),
    ("coverage_90", "Cov90"),
    ("positive_wasserstein", "Pos.W"),
    ("positive_ks", "Pos KS"),
    ("positive_tail_quantile_error", "Tail q"),
    ("tail_weighted_crps", "Tail CRPS"),
    ("top_decile_crps", "Top10 CRPS"),
]


def fmt_ms(summary: dict, key: str, decimals: int = 0) -> str:
    s = summary.get(key)
    if not s:
        return "—"
    if decimals == 0:
        return f"{s['mean']:.0f} ± {s['std']:.0f} [{s['min']:.0f},{s['max']:.0f}]"
    return f"{s['mean']:.{decimals}f} ± {s['std']:.{decimals}f}"


def _decimals_for(key: str) -> int:
    if key in ("gate_roc_auc", "gate_pr_auc", "gate_brier"):
        return 4
    if key == "gate_f1":
        return 3
    if key in ("zero_mass_error_pooled", "subgroup_zero_mass_error", "coverage_80", "coverage_90"):
        return 4
    if key.startswith("pinball") or key.endswith("crps") or key == "zero_log_loss":
        return 2
    return 2


def fmt_gate_point(m: dict, key: str) -> str:
    v = m.get(key)
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    return f"{v:.{_decimals_for(key)}f}"


def fmt_ms_key(key: str) -> int:
    if key == "positive_ks":
        return 4
    if key in ("sampling_sec",):
        return 1
    if key == "nfe_per_draw":
        return 1
    if key.startswith("pinball") or "crps" in key or key.startswith("coverage"):
        return 2
    return 0


def _row_from_candidate(c: dict, cols: list[tuple[str, str]]) -> list[str]:
    ac = c.get("across_seed_test", {})
    gate = c.get("test_gate_metrics_point", {})
    row = [c["name"]]
    for key, _ in cols:
        if key == "zero_log_loss":
            zll = ac.get("zero_log_loss")
            row.append(f"{zll['mean']:.2f} ± {zll['std']:.2f}" if zll else "—")
        elif key in (
            "gate_roc_auc", "gate_pr_auc", "gate_brier", "gate_f1",
            "zero_mass_error_pooled", "subgroup_zero_mass_error",
        ):
            row.append(fmt_gate_point(gate, key))
        elif key == "nfe_per_draw":
            v = c.get("per_seed_test", [{}])[0].get(key)
            row.append(f"{v:.1f}" if v is not None else "—")
        else:
            row.append(fmt_ms(ac, key, fmt_ms_key(key)))
    return row


def build_main_table(data: dict) -> str:
    lines = [
        "# MEPS final candidates (K=200, 5 seeds)",
        "",
        "**No single model dominates all metrics.** "
        "hybrid: best generative RMSE/MAE/CRPS; dist_ft: best positive distribution/tail. "
        "See tier tables and Pareto figure.",
        "",
        "**Zero metrics** use gate `p0(x)` only (not sample zero frequency). "
        "**Hybrid** shares the cond_residual zero gate.",
        "",
        "| Candidate | " + " | ".join(c[1] for c in MAIN_COLS) + " |",
        "|---|" + "|".join("---:" for _ in MAIN_COLS) + "|",
    ]
    by_id = {c["id"]: c for c in data["candidates"]}
    for cid in ABLATION_ORDER:
        c = by_id.get(cid)
        if not c:
            continue
        row = _row_from_candidate(c, MAIN_COLS)
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    proto = data.get("protocol", {})
    lines.append(f"- Seeds: {proto.get('seeds')}")
    lines.append(f"- Hybrid w_dist (val): **{proto.get('hybrid_w_dist')}** ({proto.get('hybrid_selection')})")
    return "\n".join(lines) + "\n"


def build_tier_table(data: dict, cols: list[tuple[str, str]], title: str, row_filter: list[str] | None = None) -> str:
    lines = [f"# {title}", "", "| Candidate | " + " | ".join(c[1] for c in cols) + " |",
             "|---|" + "|".join("---:" for _ in cols) + "|"]
    by_id = {c["id"]: c for c in data["candidates"]}
    order = row_filter or ABLATION_ORDER
    for cid in order:
        c = by_id.get(cid)
        if not c:
            continue
        row = _row_from_candidate(c, cols)
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _baseline_metrics(b: dict) -> dict:
    return b.get("metrics_after_calibration") or b.get("metrics", {})


def build_baseline_rows(baseline_data: dict) -> list[dict]:
    rows = []
    for b in baseline_data.get("baselines", []):
        m = _baseline_metrics(b)
        rows.append({
            "id": b["id"],
            "name": b.get("name", b["id"]),
            "family": "baseline",
            "mean_rmse": m.get("mean_rmse"),
            "mean_mae": m.get("mean_mae"),
            "sample_crps": m.get("sample_crps"),
            "positive_wasserstein": m.get("positive_wasserstein"),
            "positive_tail_quantile_error": m.get("positive_tail_quantile_error"),
            "metrics": m,
        })
    return rows


def build_point_forecast_table(gen_data: dict, baseline_data: dict | None) -> str:
    lines = [
        "# MEPS point forecast (RMSE / MAE)",
        "",
        "Classical two-part / XGB / LGBM / super learner are **point-prediction baselines**; "
        "they can achieve lower MAE than generative models.",
        "",
        "| Model | Family | RMSE | MAE |",
        "|---|---|---:|---:|",
    ]
    by_id = {c["id"]: c for c in gen_data["candidates"]}
    for cid in ABLATION_ORDER:
        c = by_id.get(cid)
        if not c:
            continue
        ac = c["across_seed_test"]
        lines.append(
            f"| {c['name']} | generative | "
            f"{ac['mean_rmse']['mean']:.0f} ± {ac['mean_rmse']['std']:.0f} | "
            f"{ac['mean_mae']['mean']:.0f} ± {ac['mean_mae']['std']:.0f} |"
        )
    if baseline_data:
        for b in baseline_data["baselines"]:
            m = _baseline_metrics(b)
            lines.append(
                f"| {b.get('name', b['id'])} | baseline | "
                f"{m.get('mean_rmse', float('nan')):.0f} | {m.get('mean_mae', float('nan')):.0f} |"
            )
    return "\n".join(lines) + "\n"


def build_zero_detection_table(gen_data: dict, baseline_data: dict | None) -> str:
    lines = [
        "# MEPS zero / detection metrics",
        "",
        "Baselines use val-calibrated logistic `p0` (isotonic/temperature/platt/prevalence). "
        "Before→after zero err shown for baselines where calibration applied.",
        "",
        "| Model | Family | Log loss | Brier | ROC-AUC | PR-AUC | F1 | Zero err | SG zero |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_id = {c["id"]: c for c in gen_data["candidates"]}
    for cid in ABLATION_ORDER:
        c = by_id.get(cid)
        if not c:
            continue
        ac = c["across_seed_test"]
        gate = c["test_gate_metrics_point"]
        zll = ac.get("zero_log_loss", {})
        lines.append(
            f"| {c['name']} | generative | "
            f"{zll.get('mean', float('nan')):.2f} | "
            f"{gate.get('gate_brier', float('nan')):.4f} | "
            f"{gate.get('gate_roc_auc', float('nan')):.4f} | "
            f"{gate.get('gate_pr_auc', float('nan')):.4f} | "
            f"{gate.get('gate_f1', float('nan')):.3f} | "
            f"{gate.get('zero_mass_error_pooled', float('nan')):.4f} | "
            f"{ac.get('subgroup_zero_mass_error', {}).get('mean', float('nan')):.4f} |"
        )
    if baseline_data:
        for b in baseline_data["baselines"]:
            m = _baseline_metrics(b)
            zb = b.get("zero_metrics_before", {})
            za = b.get("zero_metrics_after", m)
            zerr = (
                f"{zb.get('zero_mass_error_pooled', float('nan')):.4f}"
                f"→{za.get('zero_mass_error_pooled', m.get('zero_mass_error_pooled', float('nan'))):.4f}"
                if zb else f"{m.get('zero_mass_error_pooled', float('nan')):.4f}"
            )
            lines.append(
                f"| {b.get('name', b['id'])} | baseline | "
                f"{m.get('zero_log_loss', float('nan')):.2f} | "
                f"{m.get('gate_brier', float('nan')):.4f} | "
                f"{m.get('gate_roc_auc', float('nan')):.4f} | "
                f"{m.get('gate_pr_auc', float('nan')):.4f} | "
                f"{m.get('gate_f1', float('nan')):.3f} | "
                f"{zerr} | "
                f"{m.get('subgroup_zero_mass_error', float('nan')):.4f} |"
            )
    return "\n".join(lines) + "\n"


def build_external_baselines_table(baseline_data: dict) -> str:
    lines = [
        "# MEPS external baselines (calibrated zero gate)",
        "",
        "Point-prediction baselines on HC-243 seed=42, K=200 samples. "
        "Zero gate calibrated on validation.",
        "",
        "| Model | RMSE | MAE | CRPS | Zero err (before→after) | Brier | ROC-AUC | Cal |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for b in baseline_data.get("baselines", []):
        m = _baseline_metrics(b)
        zb = b.get("zero_metrics_before", {})
        za = b.get("zero_metrics_after", m)
        zerr = (
            f"{zb.get('zero_mass_error_pooled', float('nan')):.4f}"
            f"→{za.get('zero_mass_error_pooled', float('nan')):.4f}"
        )
        lines.append(
            f"| {b.get('name', b['id'])} | "
            f"{m.get('mean_rmse', float('nan')):.0f} | "
            f"{m.get('mean_mae', float('nan')):.0f} | "
            f"{m.get('sample_crps', float('nan')):.0f} | "
            f"{zerr} | "
            f"{m.get('gate_brier', float('nan')):.4f} | "
            f"{m.get('gate_roc_auc', float('nan')):.4f} | "
            f"{b.get('calibration_method', '—')} |"
        )
    return "\n".join(lines) + "\n"


def build_paper_results_index(out_dir: Path, fig_dir: Path) -> str:
    rel = lambda p: str(p.relative_to(ROOT))
    lines = [
        "# Paper results index",
        "",
        "## Framing",
        "",
        "- **hybrid**: best generative RMSE / MAE / CRPS",
        "- **dist_ft**: best positive distribution / tail (Pos.W, tail q)",
        "- **cond_residual**: strong RMSE/MAE ablation anchor",
        "- **Classical baselines**: point-prediction; can win MAE",
        "- **No single model dominates all metrics**",
        "",
        "## Tables",
        "",
        f"- [{rel(out_dir / 'table_point_forecast.md')}]({rel(out_dir / 'table_point_forecast.md')})",
        f"- [{rel(out_dir / 'table_distributional.md')}]({rel(out_dir / 'table_distributional.md')})",
        f"- [{rel(out_dir / 'table_zero_detection.md')}]({rel(out_dir / 'table_zero_detection.md')})",
        f"- [{rel(out_dir / 'table_external_baselines.md')}]({rel(out_dir / 'table_external_baselines.md')})",
        f"- [{rel(out_dir / 'final_candidates_with_baselines.md')}]({rel(out_dir / 'final_candidates_with_baselines.md')})",
        f"- [{rel(out_dir / 'pareto_summary.md')}]({rel(out_dir / 'pareto_summary.md')})",
        "",
        "## Figures",
        "",
        f"- [{rel(fig_dir / 'pareto_rmse_posw_tail.png')}]({rel(fig_dir / 'pareto_rmse_posw_tail.png')})",
        f"- [{rel(fig_dir / 'pareto_rmse_crps_posw.png')}]({rel(fig_dir / 'pareto_rmse_crps_posw.png')})",
        "",
    ]
    return "\n".join(lines)


def build_combined_table(gen_data: dict, baseline_data: dict | None) -> str:
    lines = [
        "# MEPS generative + classical baselines",
        "",
        "Same HC-243 split (seed=42). Baselines: K=200 samples from parametric predictive law.",
        "",
        "| Model | Family | RMSE | MAE | CRPS | Pos.W | Tail q | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_id = {c["id"]: c for c in gen_data["candidates"]}
    for cid in ABLATION_ORDER:
        c = by_id.get(cid)
        if not c:
            continue
        ac = c["across_seed_test"]
        gate = c["test_gate_metrics_point"]
        lines.append(
            f"| {c['name']} | generative | "
            f"{ac['mean_rmse']['mean']:.0f} | {ac['mean_mae']['mean']:.0f} | "
            f"{ac.get('sample_crps', {}).get('mean', float('nan')):.0f} | "
            f"{ac['positive_wasserstein']['mean']:.0f} | "
            f"{ac['positive_tail_quantile_error']['mean']:.0f} | "
            f"{gate.get('gate_roc_auc', float('nan')):.4f} |"
        )
    if baseline_data:
        for b in baseline_data.get("baselines", []):
            m = b["metrics"]
            lines.append(
                f"| {b.get('name', b['id'])} | baseline | "
                f"{m.get('mean_rmse', float('nan')):.0f} | {m.get('mean_mae', float('nan')):.0f} | "
                f"{m.get('sample_crps', float('nan')):.0f} | "
                f"{m.get('positive_wasserstein', float('nan')):.0f} | "
                f"{m.get('positive_tail_quantile_error', float('nan')):.0f} | "
                f"{m.get('gate_roc_auc', float('nan')):.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_ablation_table(data: dict) -> str:
    lines = [
        "# MEPS ablation (progressive candidates, K=200)",
        "",
        "| Step | Candidate | RMSE (mean±std) | Pos.W | Tail q | Gate AUC |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    labels = {
        "resume": "Original ZIFM",
        "logstd": "+ logstd",
        "cond_residual": "+ conditional residual",
        "dist_ft": "+ distributional FT",
        "hybrid": "+ hybrid draw_split w=0.40",
    }
    by_id = {c["id"]: c for c in data["candidates"]}
    for i, cid in enumerate(ABLATION_ORDER, 1):
        c = by_id.get(cid)
        if not c:
            continue
        ac = c["across_seed_test"]
        gate = c["test_gate_metrics_point"]
        lines.append(
            f"| {i} | {labels.get(cid, c['name'])} | "
            f"{ac['mean_rmse']['mean']:.0f} ± {ac['mean_rmse']['std']:.0f} | "
            f"{ac['positive_wasserstein']['mean']:.0f} ± {ac['positive_wasserstein']['std']:.0f} | "
            f"{ac['positive_tail_quantile_error']['mean']:.0f} ± {ac['positive_tail_quantile_error']['std']:.0f} | "
            f"{gate.get('gate_roc_auc', float('nan')):.4f} |"
        )
    lines.extend(["", "dist_ft and hybrid change **positive** generators only (hybrid uses cond gate).", ""])
    return "\n".join(lines)


def build_pareto_summary(gen_data: dict, baseline_data: dict | None, fig_dir: Path) -> str:
    rows = []
    for c in gen_data["candidates"]:
        ac = c["across_seed_test"]
        rows.append({
            "id": c["id"],
            "name": c["name"],
            "mean_rmse": ac["mean_rmse"]["mean"],
            "sample_crps": ac.get("sample_crps", {}).get("mean"),
            "positive_wasserstein": ac["positive_wasserstein"]["mean"],
            "positive_tail_quantile_error": ac["positive_tail_quantile_error"]["mean"],
        })
    if baseline_data:
        rows.extend(build_baseline_rows(baseline_data))
    frontier = plot_pareto_rmse_posw_tail(rows, fig_dir / "pareto_rmse_posw_tail.png")
    plot_pareto_rmse_crps_posw(rows, fig_dir / "pareto_rmse_crps_posw.png")
    lines = [
        "# MEPS Pareto frontier",
        "",
        "**No single model dominates all metrics.**",
        "",
        f"Non-dominated (RMSE, Pos.W, tail q): **{', '.join(frontier)}**",
        "",
        "- **hybrid**: best generative RMSE / MAE / CRPS",
        "- **dist_ft**: best positive distribution / tail (Pos.W, tail q)",
        "- **cond_residual**: strong RMSE/MAE ablation anchor",
        "- **Classical two-part / XGB / LGBM / super learner**: point-prediction baselines; can achieve lower MAE",
        "",
        f"![RMSE vs Pos.W]({fig_dir.relative_to(ROOT) / 'pareto_rmse_posw_tail.png'})",
        "",
        f"![RMSE vs CRPS]({fig_dir.relative_to(ROOT) / 'pareto_rmse_crps_posw.png'})",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    eval_path = ROOT / "runs/meps_final_eval/final_candidates_eval.json"
    if not eval_path.exists():
        print(f"Missing {eval_path}; run eval_meps_final_candidates.py first.")
        sys.exit(1)
    data = json.loads(eval_path.read_text())
    out_dir = ROOT / "runs/meps_final_eval"
    fig_dir = ROOT / "runs/figures/meps_final"
    fig_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = ROOT / "runs/meps_baselines/baseline_unified_eval.json"
    baseline_data = json.loads(baseline_path.read_text()) if baseline_path.exists() else None

    (out_dir / "final_candidates_table.md").write_text(build_main_table(data))
    (out_dir / "ablation_table.md").write_text(build_ablation_table(data))
    (out_dir / "table_point_forecast.md").write_text(build_point_forecast_table(data, baseline_data))
    (out_dir / "table_zero_detection.md").write_text(build_zero_detection_table(data, baseline_data))
    (out_dir / "table_distributional.md").write_text(
        build_tier_table(
            data, DIST_COLS,
            "MEPS distributional / tail metrics (dist_ft best Pos.W / tail)",
            ["dist_ft", "hybrid", "cond_residual", "logstd", "resume"],
        )
    )
    if baseline_data:
        (out_dir / "final_candidates_with_baselines.md").write_text(build_combined_table(data, baseline_data))
        (out_dir / "table_external_baselines.md").write_text(build_external_baselines_table(baseline_data))
    (out_dir / "pareto_summary.md").write_text(build_pareto_summary(data, baseline_data, fig_dir))
    (out_dir / "paper_results_index.md").write_text(build_paper_results_index(out_dir, fig_dir))
    print(f"Wrote tables under {out_dir}")


if __name__ == "__main__":
    main()

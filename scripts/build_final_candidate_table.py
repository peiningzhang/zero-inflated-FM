#!/usr/bin/env python3
"""Redirect to build_meps_final_tables.py (unified eval)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_meps_final_tables.py")],
        check=True,
    )
    sys.exit(0)

# --- legacy below (unused) ---
import json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_grid(path: Path) -> dict:
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    return d.get("grid", d.get("by_k", {}))


def fmt_ci(point: float, ci_low: float, ci_high: float) -> str:
    return f"{point:.0f} [{ci_low:.0f},{ci_high:.0f}]"


def fmt_row(name: str, key: str, m: dict, ci: dict | None = None) -> str:
    rmse = m["mean_rmse"]
    tail = m.get("positive_tail_quantile_error", float("nan"))
    posw = m["positive_wasserstein"]
    if ci and "mean_rmse" in ci.get("bootstrap_seed42", {}):
        b = ci["bootstrap_seed42"]["mean_rmse"]
        rmse_s = fmt_ci(b["point"], b["ci_low"], b["ci_high"])
        if "positive_tail_quantile_error" in ci["bootstrap_seed42"]:
            t = ci["bootstrap_seed42"]["positive_tail_quantile_error"]
            tail_s = fmt_ci(t["point"], t["ci_low"], t["ci_high"])
        else:
            tail_s = f"{tail:.1f}"
        if "positive_wasserstein" in ci["bootstrap_seed42"]:
            p = ci["bootstrap_seed42"]["positive_wasserstein"]
            posw_s = fmt_ci(p["point"], p["ci_low"], p["ci_high"])
        else:
            posw_s = f"{posw:.1f}"
    else:
        rmse_s, tail_s, posw_s = f"{rmse:.0f}", f"{tail:.1f}", f"{posw:.1f}"

    seed_note = ""
    if ci and "across_seed" in ci and "mean_rmse" in ci["across_seed"]:
        s = ci["across_seed"]["mean_rmse"]
        seed_note = f" | seeds μ={s['mean']:.0f} [{s['ci_low']:.0f},{s['ci_high']:.0f}]"

    return (
        f"| {name} | {key} | {rmse_s} | {m['mean_mae']:.0f} | "
        f"{m['zero_mass_error_pooled']:.4f} | {posw_s} | {tail_s} | "
        f"{m.get('pos_q90_err', float('nan')):.1f} | "
        f"{m.get('pos_q95_err', float('nan')):.1f} | "
        f"{m.get('pos_q99_err', float('nan')):.1f} |{seed_note}"
    )


def load_ci_map(unc_path: Path) -> dict[str, dict]:
    if not unc_path.exists():
        return {}
    data = json.loads(unc_path.read_text())
    out = {}
    for cand in data.get("candidates", []):
        name = cand["name"]
        boot42 = {}
        for sb in cand.get("bootstrap_per_seed", []):
            if sb.get("mean_rmse", {}).get("point") is not None:
                boot42 = sb
                break
        if not boot42 and cand.get("bootstrap_per_seed"):
            boot42 = cand["bootstrap_per_seed"][0]
        out[name] = {
            "bootstrap_seed42": boot42,
            "across_seed": cand.get("across_seed", {}),
            "per_seed": cand.get("per_seed", []),
        }
    out["_hybrid_w"] = data.get("hybrid_w_dist_val")
    out["_hybrid_rule"] = data.get("hybrid_selection_rule")
    return out


def main() -> None:
    unc = load_ci_map(ROOT / "runs/branches/final_candidates_uncertainty.json")
    hy_w = unc.get("_hybrid_w")
    hy_key = f"K200_drawsplit_w{hy_w:.2f}" if hy_w is not None else None

    cal_path = ROOT / "runs/branches/hybrid_conservative/hybrid_calibration.json"
    if cal_path.exists() and hy_w is None:
        cal = json.loads(cal_path.read_text())
        hy_w = float(cal["w_dist"])
        hy_key = f"K200_drawsplit_w{hy_w:.2f}"

    CANDIDATES = [
        ("ZIFM resume (cal)", "runs/meps_zifm_resume/multisample_cal.json", "200", "K200", "ZIFM resume (cal)"),
        ("logstd (cal)", "runs/meps_zifm_logstd/refinement/k_nfe_sweep.json", "K200_steps50", "K200_steps50", "logstd (cal)"),
        ("cond_residual", "runs/branches/cond_residual_meps/branch_eval_test.json", "K200_steps50", None, "cond_residual"),
        ("dist_ft", "runs/branches/dist_ft_meps/branch_eval_test.json", "K200_steps20", None, "dist_ft"),
    ]
    if hy_key:
        CANDIDATES.append(
            (
                f"hybrid val w={hy_w:.2f}",
                "runs/branches/hybrid_conservative/branch_eval_test.json",
                hy_key,
                None,
                f"hybrid draw_split w={hy_w:.2f}",
            )
        )

    header = (
        "| candidate | key | RMSE [boot CI] | MAE | zero | Pos.W [boot CI] | tail q [boot CI] | q90 | q95 | q99 |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]

    for name, rel, key_def, key_alt, ci_name in CANDIDATES:
        path = ROOT / rel
        grid = load_grid(path)
        if name.startswith("ZIFM resume"):
            m = grid.get(key_def)
            key = f"K={key_def}"
        else:
            m = grid.get(key_def) or (grid.get(key_alt) if key_alt else None)
            key = key_def if grid.get(key_def) else key_alt
        ci_block = unc.get(ci_name, {})
        if m:
            rows.append(fmt_row(name, key, m, ci_block))
        elif ci_block.get("per_seed"):
            m = ci_block["per_seed"][0]
            rows.append(fmt_row(name, f"{key_def} (CI only)", m, ci_block))

    text = "\n".join(rows) + "\n"
    note = (
        "\nBootstrap: unit resample (n=500 default) on test, per seed. "
        "Across-seed: mean and 2.5–97.5% over seed list.\n"
    )
    if hy_w is not None:
        note += f"Hybrid official w_dist (val, max_w_dist=0.4): **{hy_w:.3f}** ({unc.get('_hybrid_rule', '')})\n"

    out = ROOT / "runs/branches/final_candidate_table.md"
    out.write_text(text + note)
    print(text + note)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

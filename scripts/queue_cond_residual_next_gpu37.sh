#!/usr/bin/env bash
# cond_residual: K/steps sweep + tail-weighted FT; verify body-tail/dist (skip if done)
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOG="$ROOT/runs/queue_logs/cond_residual_next.log"
mkdir -p runs/queue_logs runs/branches
exec > >(tee -a "$LOG") 2>&1

BASE=runs/branches/cond_residual_meps
CFG=configs/branches/cond_residual_meps.yaml

echo "=== 1) cond_residual K/steps sweep (base ckpt) ==="
"$PY" scripts/sweep_cond_residual_eval.py \
  --config "$CFG" --run-dir "$BASE" \
  --k-values 200 500 1000 --sample-steps 40 50 60 \
  --r-tail-scale 1.0 --out "$ROOT/$BASE/sweep_k_steps.json"

echo "=== 2) tail-weighted fine-tune ==="
"$PY" scripts/finetune_cond_residual_tail.py --config configs/branches/cond_residual_tail_ft.yaml

FT=runs/branches/cond_residual_tail_ft
RSCALE=$("$PY" -c "
import json
from pathlib import Path
p=Path('$ROOT/$FT/r_tail_scale_calibration.json')
if p.exists():
    print(json.loads(p.read_text())['chosen'])
else:
    print('1.0')
")

echo "=== 3) sweep tail_ft ckpt (r_tail_scale=$RSCALE) ==="
"$PY" scripts/sweep_cond_residual_eval.py \
  --config configs/branches/cond_residual_tail_ft.yaml \
  --run-dir "$FT" --checkpoint "$ROOT/$FT/checkpoint.pt" \
  --k-values 200 500 1000 --sample-steps 40 50 60 \
  --r-tail-scale "$RSCALE" --out "$ROOT/$FT/sweep_k_steps.json"

echo "=== 4) body-tail / dist_ft (already completed in zifm_branches_resume) ==="
ls -la "$ROOT/runs/branches/body_tail_meps/branch_eval_test.json" \
  "$ROOT/runs/branches/dist_ft_meps/branch_eval_test.json" 2>/dev/null || true

"$PY" scripts/report_cond_residual_sweeps.py
echo "cond_residual next queue done."

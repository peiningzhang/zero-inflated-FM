#!/usr/bin/env bash
# Three high-risk ZIFM branches (no arch scaling, no TabCascade dual-tail)
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOG="$ROOT/runs/queue_logs/zifm_branches.log"
mkdir -p runs/queue_logs runs/branches
exec > >(tee -a "$LOG") 2>&1

K_EVAL="100 200 500"
STEPS_EVAL="20 50"

echo "=== 1) Conditional residual ZIFM ==="
"$PY" scripts/train_cond_residual_zifm.py --config configs/branches/cond_residual_meps.yaml
"$PY" scripts/fit_gate_calibration.py \
  --config configs/branches/cond_residual_meps.yaml \
  --run-dir "$ROOT/runs/branches/cond_residual_meps"
"$PY" scripts/eval_zifm_branches.py \
  --config configs/branches/cond_residual_meps.yaml \
  --branch cond_residual --run-dir runs/branches/cond_residual_meps \
  --k-values $K_EVAL --sample-steps $STEPS_EVAL

echo "=== 2) Body-tail mixture (logstd body, q90) ==="
"$PY" scripts/train_body_tail_zifm.py --config configs/branches/body_tail_meps.yaml
"$PY" scripts/eval_zifm_branches.py \
  --config configs/branches/body_tail_meps.yaml \
  --branch body_tail --run-dir runs/branches/body_tail_meps \
  --k-values $K_EVAL --sample-steps $STEPS_EVAL

echo "=== 2b) Body-tail q95 ==="
"$PY" scripts/train_body_tail_zifm.py --config configs/branches/body_tail_q95_meps.yaml
"$PY" scripts/eval_zifm_branches.py \
  --config configs/branches/body_tail_q95_meps.yaml \
  --branch body_tail --run-dir runs/branches/body_tail_q95_meps \
  --k-values $K_EVAL --sample-steps $STEPS_EVAL

echo "=== 3) Distributional fine-tune (logstd init) ==="
"$PY" scripts/finetune_dist_zifm.py --config configs/branches/dist_ft_meps.yaml
"$PY" scripts/eval_zifm_branches.py \
  --config configs/branches/dist_ft_meps.yaml \
  --branch dist_ft --run-dir runs/branches/dist_ft_meps \
  --k-values $K_EVAL --sample-steps $STEPS_EVAL

echo "=== comparison table ==="
"$PY" scripts/report_zifm_branches.py

echo "zifm branches done."

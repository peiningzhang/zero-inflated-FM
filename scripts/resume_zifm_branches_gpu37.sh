#!/usr/bin/env bash
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
exec >> runs/queue_logs/zifm_branches_resume.log 2>&1

K_EVAL="100 200 500"
STEPS_EVAL="20 50"

echo "=== resume body_tail q90 ==="
"$PY" scripts/train_body_tail_zifm.py --config configs/branches/body_tail_meps.yaml
"$PY" scripts/eval_zifm_branches.py --config configs/branches/body_tail_meps.yaml \
  --branch body_tail --run-dir runs/branches/body_tail_meps --k-values $K_EVAL --sample-steps $STEPS_EVAL

echo "=== resume body_tail q95 ==="
"$PY" scripts/train_body_tail_zifm.py --config configs/branches/body_tail_q95_meps.yaml
"$PY" scripts/eval_zifm_branches.py --config configs/branches/body_tail_q95_meps.yaml \
  --branch body_tail --run-dir runs/branches/body_tail_q95_meps --k-values $K_EVAL --sample-steps $STEPS_EVAL

echo "=== dist_ft ==="
"$PY" scripts/finetune_dist_zifm.py --config configs/branches/dist_ft_meps.yaml
"$PY" scripts/eval_zifm_branches.py --config configs/branches/dist_ft_meps.yaml \
  --branch dist_ft --run-dir runs/branches/dist_ft_meps --k-values $K_EVAL --sample-steps $STEPS_EVAL

"$PY" scripts/report_zifm_branches.py
echo "resume done."

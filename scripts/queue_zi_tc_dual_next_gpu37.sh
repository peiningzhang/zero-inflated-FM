#!/usr/bin/env bash
# Step 1: K=200 for existing dual-tail models; Step 2: train hybrid; full metrics @ K=100/200.
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

echo "=== K=200 eval: s2_dual_tail, s2_light_dual_cal ==="
for cfg in configs/zi_tc_sweep/s2_dual_tail.yaml configs/zi_tc_sweep/s2_light_dual_cal.yaml; do
  "$PY" scripts/eval_zi_tabcascade.py --config "$cfg" --k-values 50 100 200
done

echo "=== train + eval s2_dual_tail_hybrid ==="
"$PY" scripts/train_zi_tabcascade.py --config configs/zi_tc_sweep/s2_dual_tail_hybrid.yaml
"$PY" scripts/eval_zi_tabcascade.py --config configs/zi_tc_sweep/s2_dual_tail_hybrid.yaml --k-values 100 200

"$PY" scripts/compare_zi_tc_metrics.py --k 100
"$PY" scripts/compare_zi_tc_metrics.py --k 200
echo "ZI-TC dual-tail next step done."

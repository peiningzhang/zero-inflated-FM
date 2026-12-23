#!/usr/bin/env bash
# Light ZI-TabCascade improvement sweep (no aggressive tail weighting).
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

echo "=== re-eval s2_shared_mlp with K=100 protocol ==="
"$PY" scripts/eval_zi_tabcascade.py --config configs/zi_tc_sweep/s2_shared_mlp.yaml --k-values 50 100 200

for cfg in configs/zi_tc_sweep/s2_light_w.yaml \
           configs/zi_tc_sweep/s2_dual_tail.yaml \
           configs/zi_tc_sweep/s2_light_dual_cal.yaml; do
  echo "=== train $cfg ==="
  "$PY" scripts/train_zi_tabcascade.py --config "$cfg"
  echo "=== eval $cfg (K=50/100/200, primary K=100) ==="
  "$PY" scripts/eval_zi_tabcascade.py --config "$cfg" --k-values 50 100 200
done

"$PY" scripts/compare_zi_tc_k100.py
echo "ZI-TC light sweep done."

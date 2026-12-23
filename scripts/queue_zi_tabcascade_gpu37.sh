#!/usr/bin/env bash
# Train + eval ZI-TabCascade stages on gpu37 (ZIFM conda env).
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

for cfg in configs/zi_tc_synthetic_1a.yaml configs/zi_tc_synthetic_1b.yaml configs/zi_tc_synthetic_2.yaml \
  configs/zi_tc_meps_1a.yaml configs/zi_tc_meps_1b.yaml configs/zi_tc_meps_2.yaml; do
  echo "=== train $cfg ==="
  "$PY" scripts/train_zi_tabcascade.py --config "$cfg"
  echo "=== eval $cfg ==="
  "$PY" scripts/eval_zi_tabcascade.py --config "$cfg"
done

"$PY" scripts/plot_zi_tabcascade.py
echo "ZI-TabCascade queue done."

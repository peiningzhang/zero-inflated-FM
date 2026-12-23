#!/usr/bin/env bash
# Resume ZI-TC Wasserstein sweep after tail-replay fix.
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

for cfg in configs/zi_tc_sweep/s2_shared_tail.yaml \
           configs/zi_tc_sweep/s2_shared_tail_cal.yaml \
           configs/zi_tc_sweep/s1b_shared_tail.yaml; do
  echo "--- train $cfg ---"
  "$PY" scripts/train_zi_tabcascade.py --config "$cfg"
  "$PY" scripts/eval_zi_tabcascade.py --config "$cfg" --k-values 50 100 200
  "$PY" scripts/diagnose_zi_tabcascade_buckets.py --config "$cfg" --k 50
done

"$PY" scripts/compare_zi_tc_sweep.py
echo "ZI-TC Wasserstein sweep resume done."

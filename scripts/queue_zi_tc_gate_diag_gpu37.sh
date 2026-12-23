#!/usr/bin/env bash
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

for cfg in configs/zi_tc_zifm_fm_2bin.yaml configs/zi_tc_zifm_fm_dualtail.yaml; do
  echo "=== gate/FM diag: $cfg ==="
  "$PY" scripts/diagnose_zi_tc_gate_fm.py --config "$cfg" --k 100
done
echo "Gate/FM diagnostics done."

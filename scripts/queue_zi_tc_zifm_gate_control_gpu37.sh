#!/usr/bin/env bash
# ZIFM gate + recovered velocity control eval (no cascade low-res gate).
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
CFG=configs/zi_tc_zifm_gate_control.yaml

echo "=== eval ZIFM gate + control velocity ==="
"$PY" scripts/eval_zi_tabcascade.py --config "$CFG" --k-values 100 200

"$PY" scripts/diagnose_zi_tc_gate_fm.py --config configs/zi_tc_zifm_fm_control_2bin.yaml \
  --checkpoint runs/zi_tabcascade/zifm_fm_control_2bin --k 100 \
  --modes zifm_gate zifm_baseline positive_only

"$PY" scripts/compare_zi_tc_metrics.py --k 100
echo "ZIFM gate control eval done."

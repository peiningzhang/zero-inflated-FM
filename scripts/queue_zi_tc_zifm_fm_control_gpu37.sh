#!/usr/bin/env bash
# ZIFM-FM parity controls: ZIFM velocity init + velocity-only + 200 epochs (2-bin).
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
CFG=configs/zi_tc_zifm_fm_control_2bin.yaml
LOG_DIR="$ROOT/runs/queue_logs"
mkdir -p "$LOG_DIR"

echo "=== train ZIFM-FM control (init + velocity-only + 200ep) ==="
"$PY" scripts/train_zi_tabcascade.py --config "$CFG" 2>&1 | tee "$LOG_DIR/zi_tc_zifm_fm_control_train.log"

echo "=== eval K=100,200 ==="
"$PY" scripts/eval_zi_tabcascade.py --config "$CFG" --k-values 100 200 2>&1 | tee "$LOG_DIR/zi_tc_zifm_fm_control_eval.log"

echo "=== gate/FM diagnostics ==="
"$PY" scripts/diagnose_zi_tc_gate_fm.py --config "$CFG" --k 100 2>&1 | tee "$LOG_DIR/zi_tc_zifm_fm_control_gate_diag.log"

"$PY" scripts/compare_zi_tc_metrics.py --k 100
echo "ZIFM-FM control pipeline done."

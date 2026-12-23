#!/usr/bin/env bash
# 1) Tail calibration on val  2) ZIFM-gate eval (auto-loads tail_calibration.json in eval_run_dir)
# 3) Train dual-tail velocity  4) Eval dual-tail with shared tail cal
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOG="$ROOT/runs/queue_logs/zi_tc_tail_dualtail.log"
mkdir -p "$ROOT/runs/queue_logs"
exec > >(tee -a "$LOG") 2>&1

GATE_CFG=configs/zi_tc_zifm_gate_control.yaml
DUAL_CFG=configs/zi_tc_zifm_fm_dualtail_gate.yaml
TAIL_CAL=runs/zi_tabcascade/zifm_gate_control_2bin/tail_calibration.json

echo "=== Step 1: tail calibration (val, K=50) ==="
"$PY" scripts/fit_zi_tc_tail_calibration.py --config "$GATE_CFG" --k 50

echo "=== Step 2: ZIFM-gate 2bin eval (K=100,200; tail cal from eval_run_dir) ==="
"$PY" scripts/eval_zi_tabcascade.py --config "$GATE_CFG" --k-values 100 200

echo "=== Step 3: train dual-tail FM (200ep velocity-only) ==="
"$PY" scripts/train_zi_tabcascade.py --config "$DUAL_CFG"

echo "=== Step 4: dual-tail eval (ZIFM gate + tail cal) ==="
"$PY" scripts/eval_zi_tabcascade.py --config "$DUAL_CFG" --k-values 100 200

"$PY" scripts/compare_zi_tc_metrics.py --k 100
echo "Done. Tail cal: $TAIL_CAL"

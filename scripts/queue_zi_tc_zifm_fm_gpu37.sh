#!/usr/bin/env bash
# ZIFM positive-FM transplant diagnostics: 2-bin + dual-tail bucket cascade.
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
LOG_DIR="$ROOT/runs/queue_logs"
mkdir -p "$LOG_DIR"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

run_one() {
  local cfg="$1"
  local tag="$2"
  echo "=== train $tag ==="
  "$PY" scripts/train_zi_tabcascade.py --config "$cfg" 2>&1 | tee "$LOG_DIR/zi_tc_${tag}_train.log"
  echo "=== eval $tag ==="
  "$PY" scripts/eval_zi_tabcascade.py --config "$cfg" --k-values 100 200 2>&1 | tee "$LOG_DIR/zi_tc_${tag}_eval.log"
}

run_one configs/zi_tc_zifm_fm_2bin.yaml zifm_fm_2bin
run_one configs/zi_tc_zifm_fm_dualtail.yaml zifm_fm_dualtail

"$PY" scripts/compare_zi_tc_metrics.py --k 100
"$PY" scripts/compare_zi_tc_metrics.py --k 200
echo "ZIFM-FM transplant queue done."

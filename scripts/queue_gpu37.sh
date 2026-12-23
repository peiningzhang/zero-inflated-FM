#!/bin/bash
# Sequential experiment queue on gpu37 (run via nohup on the node).
set -euo pipefail

WORKDIR=/shared/healthinfolab/phz24002/Zero-inflated-FM
PYTHON=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
GPU="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_VISIBLE_DEVICES="$GPU"

cd "$WORKDIR"
mkdir -p runs/queue_logs

log() { echo "[$(date -Iseconds)] $*" | tee -a runs/queue_logs/queue_main.log; }

run_train_eval() {
  local cfg="$1"
  local run_dir
  run_dir=$(grep '^run_dir:' "configs/${cfg}" | awk '{print $2}')
  log "=== TRAIN ${cfg} (GPU ${GPU}) ==="
  $PYTHON scripts/train.py --config "configs/${cfg}" 2>&1 | tee "runs/queue_logs/train_${cfg%.yaml}.log"
  log "=== EVAL ${cfg} ==="
  $PYTHON scripts/eval.py --config "configs/${cfg}" --run-dir "$run_dir" 2>&1 | tee "runs/queue_logs/eval_${cfg%.yaml}.log"
  if [[ -f scripts/compare_meps_generative.py ]] && [[ "$cfg" == meps_* ]]; then
    log "=== PRED METRICS ${cfg} ==="
    $PYTHON scripts/compare_meps_generative.py --config "configs/${cfg}" --run-dir "$run_dir" \
      2>&1 | tee "runs/queue_logs/pred_${cfg%.yaml}.log"
  fi
  log "=== DONE ${cfg} ==="
}

log "Queue started on $(hostname) GPU=${GPU} pid=$$"

run_train_eval precip_zifm.yaml
run_train_eval precip_vanilla_cfm.yaml
run_train_eval meps_vanilla_cfm.yaml

# MEPS ZIFM prediction alignment (checkpoint from prior run)
log "=== PRED METRICS meps_zifm (existing checkpoint) ==="
$PYTHON scripts/compare_meps_generative.py --config configs/meps_zifm.yaml --run-dir runs/meps_zifm \
  2>&1 | tee runs/queue_logs/pred_meps_zifm.log

log "Queue finished."

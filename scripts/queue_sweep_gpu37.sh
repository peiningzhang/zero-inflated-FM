#!/bin/bash
# gpu37 queue: MEPS ZIFM sweep + baseline multi-sample eval
set -euo pipefail

WORKDIR=/shared/healthinfolab/phz24002/Zero-inflated-FM
PYTHON=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
GPU="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_VISIBLE_DEVICES="$GPU"

cd "$WORKDIR"
mkdir -p runs/queue_logs runs/sweep_meps

log() { echo "[$(date -Iseconds)] $*" | tee -a runs/queue_logs/queue_sweep.log; }

log "=== MEPS ZIFM sweep (GPU ${GPU}) ==="
$PYTHON scripts/run_sweep_meps.py 2>&1 | tee runs/queue_logs/sweep_meps.log

log "=== Multi-sample baseline meps_zifm (pre-sweep checkpoint) ==="
$PYTHON scripts/eval_meps_multisample.py \
  --config configs/meps_zifm.yaml \
  --run-dir runs/meps_zifm \
  --k-values 20 50 100 \
  2>&1 | tee runs/queue_logs/multisample_meps_zifm_baseline.log

BEST_CFG=$(ls runs/sweep_meps/*.yaml 2>/dev/null | head -1)
if [[ -f runs/sweep_meps/best_trial.json ]]; then
  BEST_ID=$(python3 -c "import json; print(json.load(open('runs/sweep_meps/best_trial.json'))['id'])")
  BEST_CFG="runs/sweep_meps/${BEST_ID}.yaml"
  BEST_RUN=$(python3 -c "import json; print(json.load(open('runs/sweep_meps/best_trial.json'))['run_dir'])")
  log "=== Best sweep trial: ${BEST_ID} ==="
  cp "$BEST_CFG" configs/meps_zifm_best.yaml
  sed -i "s|run_dir:.*|run_dir: ${BEST_RUN}|" configs/meps_zifm_best.yaml 2>/dev/null || true
fi

log "Queue sweep finished."

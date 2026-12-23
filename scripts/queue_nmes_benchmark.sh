#!/usr/bin/env bash
# NMES: baselines (CPU) + generative train/eval (GPU).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
LOG="${ROOT}/runs/queue_logs/nmes_benchmark.log"
mkdir -p "${ROOT}/runs/queue_logs"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== NMES benchmark $(date -Is) GPU=${CUDA_VISIBLE_DEVICES} ==="
$PY scripts/eval_meps_baselines_unified.py --calibrate --config configs/nmes_baselines.yaml
bash scripts/queue_nmes_generative.sh
echo "=== master done ==="

#!/usr/bin/env bash
# GPU: train 9-cell synthetic pilot + eval generative + plot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONUNBUFFERED=1
LOG="${ROOT}/runs/queue_logs/synthetic_generative.log"
mkdir -p "${ROOT}/runs/queue_logs" "${ROOT}/runs/synthetic_benchmark"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== Synthetic generative benchmark $(date -Is) GPU=${CUDA_VISIBLE_DEVICES} ==="
$PY scripts/train_synthetic_cell.py --cell all
$PY scripts/eval_synthetic_generative_benchmark.py
$PY scripts/plot_synthetic_generative_benchmark.py
echo "=== done ==="

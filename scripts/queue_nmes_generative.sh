#!/usr/bin/env bash
# NMES generative train + eval (baselines assumed done).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
LOG="${ROOT}/runs/queue_logs/nmes_generative.log"
mkdir -p "${ROOT}/runs/queue_logs"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== NMES generative $(date -Is) GPU=${CUDA_VISIBLE_DEVICES} ==="
$PY scripts/train_nmes_generative.py
$PY scripts/eval_meps_final_candidates.py --config configs/nmes_final_candidates.yaml --out-dir runs/nmes_final_eval --skip-k-sweep
$PY scripts/build_nmes_benchmark_tables.py
echo "=== done ==="

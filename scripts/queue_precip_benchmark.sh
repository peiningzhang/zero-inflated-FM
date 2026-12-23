#!/usr/bin/env bash
# Precip unified benchmark (GPU optional for generative sampling).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
LOG="${ROOT}/runs/queue_logs/precip_benchmark.log"
mkdir -p "${ROOT}/runs/queue_logs" "${ROOT}/runs/precip_benchmark"
export PYTHONUNBUFFERED=1
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== Precip benchmark $(date -Is) ==="
$PY scripts/eval_unified_benchmark.py --dataset precip
echo "=== done ==="

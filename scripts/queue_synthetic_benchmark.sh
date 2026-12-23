#!/usr/bin/env bash
# Synthetic benchmark grid (CPU).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
LOG="${ROOT}/runs/queue_logs/synthetic_benchmark.log"
mkdir -p "${ROOT}/runs/queue_logs" "${ROOT}/runs/synthetic_benchmark"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== Synthetic benchmark $(date -Is) ==="
$PY scripts/eval_synthetic_benchmark.py
echo "=== done ==="

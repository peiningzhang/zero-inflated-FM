#!/usr/bin/env bash
# CPU unified MEPS classical baseline eval.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
LOG="${ROOT}/runs/queue_logs/meps_baselines_unified.log"
mkdir -p "${ROOT}/runs/queue_logs"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== MEPS baselines unified $(date -Is) ==="
$PY scripts/eval_meps_baselines_unified.py
$PY scripts/build_meps_final_tables.py
echo "=== done ==="

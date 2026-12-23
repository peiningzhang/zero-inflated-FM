#!/usr/bin/env bash
# CPU: calibrated MEPS baselines + rebuild tables.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
LOG="${ROOT}/runs/queue_logs/meps_baseline_calibration.log"
mkdir -p "${ROOT}/runs/queue_logs"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== MEPS baseline calibration $(date -Is) ==="
$PY scripts/eval_meps_baselines_unified.py --calibrate
$PY scripts/build_meps_final_tables.py
echo "=== done ==="

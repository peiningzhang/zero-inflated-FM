#!/usr/bin/env bash
# Unified MEPS final eval + tables + plots + protocol audit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
LOG="${ROOT}/runs/queue_logs/meps_final_eval.log"
mkdir -p "${ROOT}/runs/queue_logs" "${ROOT}/runs/meps_final_eval"
export PYTHONUNBUFFERED=1
exec > >(tee -a "$LOG") 2>&1
cd "$ROOT"
echo "=== MEPS final eval $(date -Is) ==="
$PY scripts/audit_hybrid_eval_protocol.py
$PY scripts/eval_meps_final_candidates.py --bootstrap 500
$PY scripts/build_meps_final_tables.py
$PY scripts/plot_meps_final_diagnostics.py
$PY scripts/audit_hybrid_eval_protocol.py
echo "=== done ==="

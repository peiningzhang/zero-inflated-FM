#!/usr/bin/env bash
# Val selection (max_w_dist=0.4) + test eval + bootstrap/multi-seed CI.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
LOG="${ROOT}/runs/queue_logs/hybrid_conservative.log"
mkdir -p "${ROOT}/runs/queue_logs"
exec > >(tee -a "$LOG") 2>&1
cd "$ROOT"
echo "=== hybrid max_w=0.4 + CI $(date -Is) ==="
$PY scripts/fit_hybrid_conservative.py
$PY scripts/eval_hybrid_conservative.py --k-values 200 500
$PY scripts/finalize_hybrid_eval.py
$PY scripts/eval_final_candidates_uncertainty.py --seeds 42 142 242 342 442 --n-bootstrap 500
$PY scripts/build_final_candidate_table.py
echo "=== done ==="

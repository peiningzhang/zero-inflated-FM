#!/usr/bin/env bash
# Master queue: P0 calibration (CPU) then P1 synthetic (GPU).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="${ROOT}/runs/queue_logs/paper_evidence_master.log"
mkdir -p "${ROOT}/runs/queue_logs"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
echo "=== Paper evidence P0-P3 $(date -Is) ==="
bash scripts/queue_meps_baseline_calibration.sh
bash scripts/queue_synthetic_generative_benchmark.sh
echo "=== master done ==="

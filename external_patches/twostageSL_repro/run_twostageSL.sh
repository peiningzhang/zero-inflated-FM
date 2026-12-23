#!/usr/bin/env bash
# Run twostageSL reproduction on HPC (uses conda env tabcascade).
set -euo pipefail

ROOT="/shared/healthinfolab/phz24002/Zero-inflated-FM/external/twostageSL"
export PATH="/shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin:${PATH:-}"

cd "$ROOT"
mkdir -p repro/runs repro/queue_logs

MODE="${1:-smoke}"
LOG="repro/queue_logs/${MODE}_$(date +%Y%m%d_%H%M%S).log"

case "$MODE" in
  smoke)
    Rscript repro/run_synthetic_smoke.R 2>&1 | tee "$LOG"
    ;;
  meps-quick)
    Rscript repro/run_meps_paper.R --quick --engine paper 2>&1 | tee "$LOG"
    ;;
  meps-full)
    Rscript repro/run_meps_paper.R --engine paper 2>&1 | tee "$LOG"
    ;;
  *)
    echo "Usage: $0 [smoke|meps-quick|meps-full]"
    exit 1
    ;;
esac

echo "Log: $LOG"

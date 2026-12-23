#!/usr/bin/env bash
# Full MEPS 2016->2017 two-stage super learner (Zhao et al. 2022) on gpu28.
set -euo pipefail

ROOT="/shared/healthinfolab/phz24002/Zero-inflated-FM/external/twostageSL"
export PATH="/shared/healthinfolab/phz24002/anaconda3/envs/tabcascade/bin:${PATH:-}"

cd "$ROOT"
mkdir -p repro/runs repro/queue_logs

LOG="repro/queue_logs/meps_full_$(date +%Y%m%d_%H%M%S).log"

{
  echo "[$(date -Iseconds)] meps-full started on $(hostname) pid=$$"
  echo "R: $(which R)"
  Rscript repro/run_meps_paper.R --engine paper --stage1-auc
  echo "[$(date -Iseconds)] meps-full finished exit=$?"
} 2>&1 | tee "$LOG"

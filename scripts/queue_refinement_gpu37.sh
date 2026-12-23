#!/bin/bash
set -euo pipefail
WORKDIR=/shared/healthinfolab/phz24002/Zero-inflated-FM
PYTHON=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
cd "$WORKDIR"
$PYTHON scripts/run_meps_refinement.py 2>&1 | tee runs/queue_logs/refinement.log

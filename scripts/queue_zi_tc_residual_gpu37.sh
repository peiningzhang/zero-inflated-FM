#!/usr/bin/env bash
# Residual ZI-TabCascade queue: blend-only sweep first, then train residual.
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

echo "=== Variant B: blend-only alpha grid ==="
"$PY" scripts/eval_zi_tabcascade_residual.py --config configs/zi_tc_residual_meps.yaml --mode blend --k-values 100 200

echo "=== Variant A: residual training ==="
"$PY" scripts/train_zi_tabcascade_residual.py --config configs/zi_tc_residual_meps.yaml

echo "=== Variant A: residual eval ==="
"$PY" scripts/eval_zi_tabcascade_residual.py --config configs/zi_tc_residual_meps.yaml --mode residual --k-values 100 200

echo "=== Compare table K=100/K=200 ==="
"$PY" scripts/compare_zi_tc_metrics.py --k 100
"$PY" scripts/compare_zi_tc_metrics.py --k 200

echo "ZI-TC residual queue done."

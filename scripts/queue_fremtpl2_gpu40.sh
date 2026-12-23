#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
LOG="${ROOT}/runs/queue_logs/fremtpl2_gpu40.log"
mkdir -p "${ROOT}/runs/queue_logs"
cd "$ROOT"
exec > >(tee -a "$LOG") 2>&1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

echo "=== freMTPL2 benchmark $(date -Is) host=$(hostname) ==="
$PY scripts/download_fremtpl2.py
$PY scripts/eval_meps_baselines_unified.py --calibrate --config configs/fremtpl2_baselines.yaml
$PY scripts/train_fremtpl2_generative.py
$PY scripts/eval_meps_final_candidates.py \
  --config configs/fremtpl2_final_candidates.yaml \
  --out-dir runs/fremtpl2_final_eval \
  --skip-k-sweep
$PY scripts/build_fremtpl2_benchmark_tables.py
echo "=== done ==="

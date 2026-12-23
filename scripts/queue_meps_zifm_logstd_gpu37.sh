#!/usr/bin/env bash
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
RUN=runs/meps_zifm_logstd
CFG=configs/meps_zifm_logstd.yaml
LOG="$ROOT/runs/queue_logs/meps_zifm_logstd.log"
mkdir -p runs/queue_logs
exec > >(tee -a "$LOG") 2>&1

echo "=== train logstd ==="
"$PY" scripts/train.py --config "$CFG"
echo "=== gate cal ==="
"$PY" scripts/fit_gate_calibration.py --config "$CFG" --run-dir "$ROOT/$RUN"
echo "=== eval K=100,200 ==="
"$PY" scripts/eval_meps_multisample.py --config "$CFG" --run-dir "$ROOT/$RUN" --k-values 100 200
"$PY" scripts/eval_meps_multisample.py --config "$CFG" --run-dir "$ROOT/$RUN" --k-values 100 200 --use-calibration
echo "done."

#!/usr/bin/env bash
# Resume ZIFM arch queue after enc train (gate cal + eval + deep full pipeline).
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOG="$ROOT/runs/queue_logs/zifm_arch_resume.log"
mkdir -p "$ROOT/runs/queue_logs"
exec > >(tee -a "$LOG") 2>&1

enc_dir="$ROOT/runs/zifm_arch/enc_meps"
if [[ -f "$enc_dir/checkpoint.pt" ]]; then
  echo "=== gate cal enc (resume) ==="
  "$PY" scripts/fit_gate_calibration.py --config configs/zifm_arch/enc_meps.yaml --run-dir "$enc_dir"
  echo "=== eval enc ==="
  "$PY" scripts/eval_meps_multisample.py --config configs/zifm_arch/enc_meps.yaml --run-dir "$enc_dir" --k-values 100 200
  "$PY" scripts/eval_meps_multisample.py --config configs/zifm_arch/enc_meps.yaml --run-dir "$enc_dir" --k-values 100 200 --use-calibration
fi

deep_cfg=configs/zifm_arch/deep_meps.yaml
deep_dir="$ROOT/runs/zifm_arch/deep_meps"
if [[ ! -f "$deep_dir/checkpoint.pt" ]]; then
  echo "=== train deep ==="
  "$PY" scripts/train.py --config "$deep_cfg"
fi
echo "=== gate cal deep ==="
"$PY" scripts/fit_gate_calibration.py --config "$deep_cfg" --run-dir "$deep_dir"
echo "=== eval deep ==="
"$PY" scripts/eval_meps_multisample.py --config "$deep_cfg" --run-dir "$deep_dir" --k-values 100 200
"$PY" scripts/eval_meps_multisample.py --config "$deep_cfg" --run-dir "$deep_dir" --k-values 100 200 --use-calibration

"$PY" scripts/compare_zifm_arch.py --k 100
"$PY" scripts/compare_zifm_arch.py --k 100 --calibrated
"$PY" scripts/compare_zifm_arch.py --k 200 --calibrated
echo "ZIFM arch resume done."

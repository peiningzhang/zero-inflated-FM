#!/usr/bin/env bash
# ZIFM architecture ablation: enc + deep (+ optional dual); train, gate cal, eval K=100/200
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY="${PY:-/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOG="$ROOT/runs/queue_logs/zifm_arch.log"
mkdir -p "$ROOT/runs/queue_logs" "$ROOT/runs/zifm_arch"
exec > >(tee -a "$LOG") 2>&1

run_arch() {
  local cfg="$1"
  local name="$2"
  local run_dir
  run_dir=$(python3 -c "import yaml; print(yaml.safe_load(open('$cfg'))['run_dir'])")
  echo "=== train $name ==="
  "$PY" scripts/train.py --config "$cfg"
  echo "=== gate cal $name ==="
  "$PY" scripts/fit_gate_calibration.py --config "$cfg" --run-dir "$ROOT/$run_dir"
  echo "=== eval $name K=100,200 ==="
  "$PY" scripts/eval_meps_multisample.py --config "$cfg" --run-dir "$ROOT/$run_dir" --k-values 100 200
  "$PY" scripts/eval_meps_multisample.py --config "$cfg" --run-dir "$ROOT/$run_dir" --k-values 100 200 --use-calibration --out "$ROOT/$run_dir/multisample_cal_by_k.json"
}

run_arch configs/zifm_arch/enc_meps.yaml enc
run_arch configs/zifm_arch/deep_meps.yaml deep

"$PY" scripts/compare_zifm_arch.py --k 100
"$PY" scripts/compare_zifm_arch.py --k 100 --calibrated
"$PY" scripts/compare_zifm_arch.py --k 200 --calibrated
echo "ZIFM arch ablation done."

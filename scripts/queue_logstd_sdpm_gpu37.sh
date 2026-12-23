#!/usr/bin/env bash
# SDPM target-space refinement suite on meps_zifm_logstd (gpu37 GPU1)
set -euo pipefail
ROOT=/shared/healthinfolab/phz24002/Zero-inflated-FM
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOG="$ROOT/runs/queue_logs/logstd_sdpm.log"
mkdir -p runs/queue_logs
exec > >(tee -a "$LOG") 2>&1

RUN=runs/meps_zifm_logstd
CFG=configs/meps_zifm_logstd.yaml
REF="$RUN/refinement"

echo "=== 1) Fit target refinements on val ==="
"$PY" scripts/fit_zifm_target_refinement.py --config "$CFG" --run-dir "$ROOT/$RUN"

echo "=== 2) Test eval K=100,200 per refinement ==="
for m in affine piecewise_affine quantile_match; do
  "$PY" scripts/eval_meps_multisample_refined.py \
    --config "$CFG" --run-dir "$ROOT/$RUN" \
    --k-values 100 200 --use-calibration \
    --target-refinement "$ROOT/$REF/target_refinement_${m}.json" \
    --out "$ROOT/$REF/test_${m}_steps50.json"
done
"$PY" scripts/report_logstd_refinement.py --run-dir "$RUN" --k 100
"$PY" scripts/report_logstd_refinement.py --run-dir "$RUN" --k 200

echo "=== 3) tail_scale grid (120ep + gate cal + K100 eval) ==="
for ts in 1.0 1.5 2.0 2.5 3.0; do
  ts_name=$(echo "$ts" | tr '.' 'p')
  RDIR="runs/meps_zifm_logstd_ts${ts_name}"
  if [[ "$ts" == "2.0" && -f "$ROOT/$RUN/checkpoint.pt" ]]; then
    echo "skip train ts=2.0 (use $RUN)"
    RDIR="$RUN"
  else
    cat > "configs/meps_zifm_logstd_ts${ts_name}.yaml" <<EOF
dataset: meps
method: zifm
zifm_arch: baseline
batch_size: 512
epochs: 120
lr: 0.001
hidden: 256
seed: 42
sample_steps: 50
log_positive: true
log_standardize: true
tail_scale: ${ts}
lambda_gate: 1.0
lambda_cfm: 1.0
device: cuda
run_dir: ${RDIR}
EOF
    "$PY" scripts/train.py --config "configs/meps_zifm_logstd_ts${ts_name}.yaml"
    "$PY" scripts/fit_gate_calibration.py --config "configs/meps_zifm_logstd_ts${ts_name}.yaml" --run-dir "$ROOT/$RDIR"
  fi
  CFG_TS="configs/meps_zifm_logstd_ts${ts_name}.yaml"
  [[ "$ts" == "2.0" ]] && CFG_TS="$CFG"
  "$PY" scripts/eval_meps_multisample.py \
    --config "$CFG_TS" --run-dir "$ROOT/$RDIR" \
    --k-values 100 --use-calibration \
    --out "$ROOT/$RDIR/tailscale_eval_k100_cal.json"
done

echo "=== 4) K/NFE sweep (best val tail_q refinement) ==="
BEST_REF="$ROOT/$REF/target_refinement_affine.json"
BEST_REF=$("$PY" -c "
import json
from pathlib import Path
p=Path('$ROOT/$REF/fit_summary_val.json')
if not p.exists():
    print('$ROOT/$REF/target_refinement_affine.json')
    raise SystemExit
rows=json.loads(p.read_text())
best=min(rows, key=lambda r: (r['positive_tail_quantile_error'], r['mean_rmse']))
print('$ROOT/$REF/target_refinement_'+best['method']+'.json')
")
echo "best_refinement=$BEST_REF"
"$PY" scripts/sweep_logstd_k_nfe.py \
  --config "$CFG" --run-dir "$RUN" \
  --target-refinement "$BEST_REF" --use-calibration \
  --out "$ROOT/$REF/k_nfe_sweep.json"

echo "=== 5) SDPM continuous zero ablation (optional) ==="
"$PY" scripts/ablate_sdpm_zero_latent.py --config "$CFG" --run-dir "$RUN" || true

echo "logstd SDPM suite done."

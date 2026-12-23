#!/bin/bash
# Run TabCascade reproduction on gpu37 (conda tabcascade env + CUDA).
set -euo pipefail

WORKDIR=/shared/healthinfolab/phz24002/Zero-inflated-FM
TAB_ROOT="${WORKDIR}/external/tabcascade"
CONDA_ENV=/shared/healthinfolab/phz24002/anaconda3/envs/tabcascade
PYTHON="${CONDA_ENV}/bin/python"
GPU_ID="${CUDA_VISIBLE_DEVICES:-1}"
EXTRA_ARGS=("$@")

ssh gpu37 "set -euo pipefail
  source /shared/healthinfolab/phz24002/anaconda3/etc/profile.d/conda.sh
  conda activate ${CONDA_ENV}
  export CUDA_VISIBLE_DEVICES=${GPU_ID}
  cd ${TAB_ROOT}
  if ! ${PYTHON} -c 'from disttree import DistTree' 2>/dev/null; then
    ${PYTHON} disttree/model.py
  fi
  cd ${WORKDIR}
  ${PYTHON} ${WORKDIR}/scripts/run_tabcascade_repro.py ${EXTRA_ARGS[*]}
"

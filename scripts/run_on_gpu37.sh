#!/bin/bash
# Run a command on gpu37 using an idle GPU (default GPU 1).
set -euo pipefail
GPU_ID="${CUDA_VISIBLE_DEVICES:-1}"
PYTHON=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
WORKDIR=/shared/healthinfolab/phz24002/Zero-inflated-FM

ssh gpu37 "cd ${WORKDIR} && CUDA_VISIBLE_DEVICES=${GPU_ID} ${PYTHON} $*"

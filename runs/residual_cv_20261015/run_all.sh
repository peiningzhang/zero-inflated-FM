#!/bin/bash
# Usage: bash run_all.sh <gpu>   (runs sequentially; skips finished runs)
cd "$(dirname "$0")"
PY=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
for fold in 0 1 2 3 4; do
  for ts in 42 1042 2042; do
    CUDA_VISIBLE_DEVICES=$1 $PY cv_pipeline.py --fold $fold --train-seed $ts --k 1000 >> logs/fold${fold}_seed${ts}.log 2>&1
  done
done
echo ALLDONE >> logs/all.log

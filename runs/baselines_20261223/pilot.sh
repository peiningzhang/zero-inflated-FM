cd /shared/healthinfolab/phz24002/Zero-inflated-FM/runs/baselines_20261223
export PYTHONNOUSERSITE=1 TABPFN_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 HF_HOME=$PWD/hf TABPFN_MODEL_CACHE_DIR=$PWD/tabpfn_weights
P=/shared/healthinfolab/phz24002/anaconda3/envs/zifm_baselines/bin/python
time timeout 500 $P test_score.py
t(){ timeout 400 $P - "$1" 2 <<PY 2>&1 | tail -8
import sys,time; from baselines import *
d=dict(np.load(H/'data/fold0.npz'))
d['x_val'],d['y_val']=d['x_val'][:600],d['y_val'][:600]
t=time.time(); r=GRID[M][0](d,$2,42,['val'])['val']; print(M,$2,round(time.time()-t,1),'s',{k:round(float(v.mean()),3) for k,v in r.items()})
PY
}
t tabpfn "('raw',)" & t lgbq "('raw',15,50)"; wait
t tabpfn "('log',)" & t treeffuser "('log',0)"; wait

cd /shared/healthinfolab/phz24002/Zero-inflated-FM/runs/baselines_20261223
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 timeout 200 /shared/healthinfolab/phz24002/anaconda3/envs/zifm_baselines/bin/python - <<PY 2>&1 | tail -15
import sys; sys.argv=['x','qrf','2']
import time; from baselines import *; from treeffuser import Treeffuser; from gputrees import GPUTrees
d=dict(np.load(H/'data/fold0.npz')); m=Treeffuser(seed=42,n_jobs=2); m.fit(d['x_train'].astype(float),fwd['log'](d['y_train'].astype(float)))
print([k for k in vars(m) if 'score' in k])
sm=m.score_model if hasattr(m,'score_model') else m._score_model
x=d['x_val'][:300].astype(float); a=m.sample(x,50,seed=1,n_parallel=50); old=sm.models; sm.models=[GPUTrees(q) for q in old]
b=m.sample(x,50,seed=1,n_parallel=50); print('max |cpu-gpu| of draws',abs(a-b).max(),'depth',sm.models[0].depth,'trees',len(sm.models[0].root))
g=sm.models[0]; x=d['x_val'][:300].astype(float)
a=m.sample(x,400,seed=1,n_parallel=400); g.tile=300; b=m.sample(x,400,seed=1,n_parallel=400); print('table vs walk',abs(a-b).max(),'y cuts',len(g.yth))
x=d['x_test'].astype(float); print('unique x',len(np.unique(x,axis=0)),len(x)); g.tile=len(x)
t=time.time(); m.sample(x,1000,seed=1,n_parallel=1000,n_steps=5); print('4.5M draws, 5 of 50 steps',round(time.time()-t,1),'s')
PY
sleep 12; tail -n 2 logs/tabpfn.log logs/qrf.log; nvidia-smi --query-gpu=index,memory.used --format=csv

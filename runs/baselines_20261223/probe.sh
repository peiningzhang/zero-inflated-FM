cd /shared/healthinfolab/phz24002/Zero-inflated-FM/runs/baselines_20261223
OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 timeout 280 /shared/healthinfolab/phz24002/anaconda3/envs/zifm_baselines/bin/python - x 2 <<PY 2>&1 | tail -12
import sys; sys.argv=['x','qrf','2']
import time; from baselines import *; from treeffuser import Treeffuser
d=dict(np.load(H/'data/fold0.npz'))
for t in ('raw','log'):
    a=time.time(); m=Treeffuser(seed=42,n_jobs=2); m.fit(d['x_train'].astype(float),fwd[t](d['y_train'].astype(float))); b=time.time()
    print(t,'fit',round(b-a,1),'trees',getattr(m,'n_estimators_true',None))
    for p in (20,100):
        a=time.time(); m.sample(d['x_val'][:500].astype(float),100,seed=1,n_parallel=p); print(' 50k draws n_parallel',p,round(time.time()-a,1),flush=True)
PY

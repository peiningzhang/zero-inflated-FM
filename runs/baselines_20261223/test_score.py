import sys; sys.argv=['x','qrf','2']; import numpy as np
from baselines import *
r=np.random.default_rng(0); n,K=6,40; y=r.exponential(1,n); p=np.maximum(r.normal(0,1,(n,K)),0); w=r.dirichlet(np.ones(K),n)
b=np.array([(w[i]*abs(p[i]-y[i])).sum()-.5*(w[i][:,None]*w[i]*abs(p[i][:,None]-p[i])).sum() for i in range(n)])
print('crps',abs(score(y,p,w)['crps']-b).max())
s=np.sort(p[0]); print('common support',abs(score(y,s,w)['crps']-score(y,np.tile(s,(n,1)),w)['crps']).max()); print('grid',GW.sum(),len(GU))
# own QRF weights vs the package's quantiles
from quantile_forest import RandomForestQuantileRegressor as RF
d=dict(np.load(H/'data/fold0.npz')); out=qrf(d,('raw',40,1.),42,['val'])['val']
m=RF(n_estimators=500,min_samples_leaf=40,max_features=1.,random_state=42,n_jobs=2,max_samples_leaf=None).fit(d['x_train'],d['y_train'].astype(float))
q=m.predict(d['x_val'],quantiles=[.95,.99]); yv=d['y_val'].astype(float); print('q95/q99 own',out['q95'].mean(),out['q99'].mean(),'package',pin(yv,q[:,0],.95).mean(),pin(yv,q[:,1],.99).mean())

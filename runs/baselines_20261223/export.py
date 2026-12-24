"""Run in the zifm env: write the October folds to npz for the baseline env."""
import sys; from pathlib import Path; import numpy as np
R=Path('/shared/healthinfolab/phz24002/Zero-inflated-FM'); H=Path(__file__).resolve().parent
sys.path[:0]=[str(R),str(R/'runs/residual_cv_20261015')]
import cv_pipeline as cv
(H/'data').mkdir(exist_ok=True)
for f in range(5):
    s,_,idx=cv.cv_split(f)
    for sd in (42,1042,2042):
        o=np.load(R/f'runs/residual_cv_20261015/runs/fold{f}_seed{sd}/row_index.npz'); assert all(np.array_equal(idx[k],o[k]) for k in idx)
        assert np.array_equal(np.load(R/f'runs/mean_drift_20261223/runs/fold{f}_seed{sd}/rows.npz')['y_test'],s['test'][1].astype(float))
    np.savez(H/f'data/fold{f}.npz',**{f'{a}_{k}':v for k in s for a,v in zip('xy',s[k])})
    print(f,{k:(v[0].shape,round(float((v[1]<=0).mean()),4),float(v[1].max())) for k,v in s.items()})

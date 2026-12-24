import json, sys, numpy as np; from pathlib import Path
H=Path(__file__).resolve().parent; S=(42,1042,2042); A=H.parent/'mean_drift_20261223/runs'
Z={(f,s):np.load(A/f'fold{f}_seed{s}/rows.npz') for f in range(5) for s in S}; ME=('crps','q95','q99','mae','q50','q90')
Y=[Z[f,42]['y_test'] for f in range(5)]; N=sum(map(len,Y))
def load(m):
    out={}
    for f in range(5):
        if m in('ema_final','empirical','final'): g=lambda s,k:Z[f,s][f'test_{m}_{k}']
        else:
            z=np.load(H/f'runs/{m}_fold{f}.npz'); assert np.array_equal(z['y_test'].astype(float),Y[f]); g=lambda s,k,z=z:z[f'{s}_test_{k}']
        for k in ME+('mean',): out[f,k]=np.stack([np.abs(g(s,'mean')-Y[f]) if k=='mae' else g(s,k) for s in S],1)
    return out
have=[m for m in('qrf','lgbq','treeffuser','tabpfn') if all((H/f'runs/{m}_fold{f}.json').exists() for f in range(5))]
D={m:load(m) for m in['ema_final','empirical']+have}
print('mean over 15 models; ratio = predicted/true mean (range over models)')
print('%-11s'%''+''.join('%9s'%k for k in ME)+'   ratio')
for m,d in D.items():
    r=np.array([d[f,'mean'].mean(0)/Y[f].mean() for f in range(5)])
    print('%-11s'%m+''.join('%9.1f'%(sum(d[f,k].sum() for f in range(5))/3/N) for k in ME)+'   %.2f-%.2f'%(r.min(),r.max()))
rng=np.random.default_rng(0); B=1000
I=[[rng.integers(0,len(Y[f]),len(Y[f])) for f in range(5)] for _ in range(B)]; J=rng.integers(0,3,(B,5,3)); J2=rng.integers(0,3,(B,5,3)); res={}; ok=[]
print('\nEMA flow minus baseline, % of baseline; negative favours flow')
for m in ['empirical']+have:
    res[m]={}
    for k in ME:
        a,b=[[D[q][f,k] for f in range(5)] for q in('ema_final',m)]; ref=sum(x.sum() for x in b)/3/N
        e=sum((x-y).sum() for x,y in zip(a,b))/3/N/ref*100
        jb=J if m=='empirical' else J2   # Empirical shares the flow's seeds; baseline seeds are independent
        bs=[sum((a[f][I[i][f]].mean(0)[J[i,f]].mean()-b[f][I[i][f]].mean(0)[jb[i,f]].mean())*len(Y[f]) for f in range(5))/N/ref*100 for i in range(B)]
        fold=[(x.mean()/y.mean()-1)*100 for x,y in zip(a,b)]; res[m][k]={'pct':e,'ci':np.percentile(bs,[2.5,97.5]).tolist(),'folds':fold}
        print('%-11s %-4s %+6.2f%% [%+.2f, %+.2f] folds %s'%(m,k,e,*res[m][k]['ci'],np.round(fold,1).tolist()))
    if m!='empirical':
        p=res[m]['q99']['ci'][1]<0 and res[m]['crps']['ci'][0]<=0; ok.append(p); print('   -> criterion',m,'PASS' if p else 'FAIL')
print('\nDECISION:','incomplete' if len(have)<4 else 'CONTINUE' if all(ok) else 'STOP')
for m in have: print(m,[json.loads((H/f'runs/{m}_fold{f}.json').read_text())['best'] for f in range(5)])
(H/'baseline_results.json').write_text(json.dumps(res,indent=1))

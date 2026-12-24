import json,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent; S=(42,1042,2042); T=('final','best','ema_final','ema_best')
D={(f,s):json.loads((H/'runs'/f'fold{f}_seed{s}'/'done.json').read_text()) for f in range(5) for s in S}
Z={k:np.load(H/'runs'/f'fold{k[0]}_seed{k[1]}'/'rows.npz') for k in D}
assert all(d['weight_diff']==0 for d in D.values())
chk=[max(abs(a/b-1) for a,b in [d['evaluator_check_new_old'][m+'_mean']]) for d in D.values() for m in('flow','empirical')]
print('evaluator max |mean diff| vs October %.4f'%max(chk))
sdf=lambda R:float(np.sqrt(np.log(R).var(1,ddof=1).mean()))
res={}
def ratio(t,sp='test',base='empirical'):
    return np.array([[Z[f,s][f'{sp}_{t}_mean'].mean()/(Z[f,s][f'{sp}_{base}_mean'].mean() if base else Z[f,s]['y_'+sp].mean()) for s in S] for f in range(5)])
print('Empirical/true',np.round(ratio('empirical',base=None),2).tolist(),'seed SD %.3f'%sdf(ratio('empirical',base=None)))
rng=np.random.default_rng(0)
I=[[rng.integers(0,len(Z[f,42]['y_test']),len(Z[f,42]['y_test'])) for f in range(5)] for _ in range(1000)]; J=rng.integers(0,3,(1000,5,3))
for t in T:
    R=ratio(t); off=np.abs(R-1); sd=sdf(R)
    v='REMOVED' if sd<=.05 and off.max()<=.1 else 'PERSISTS' if sd>=.1 or (off>.2).sum()>=3 else 'INCONCLUSIVE'
    out={'ratio_to_empirical':R.tolist(),'ratio_to_true':ratio(t,base=None).tolist(),'seed_sd':sd,'max_off':float(off.max()),'n_off_20':int((off>.2).sum()),'verdict':v}
    print('\n==',t,'seedSD %.3f max off %.2f n>20%% %d n>10%% %d %s'%(sd,off.max(),(off>.2).sum(),(off>.1).sum(),v)); print(np.round(R,2).tolist())
    for m in('crps','q95','q99','mae'):
        def g(f,s,n):
            z=Z[f,s]; return np.abs(z[f'test_{n}_mean']-z['y_test']) if m=='mae' else z[f'test_{n}_{m}']
        d=[np.stack([g(f,s,t)-g(f,s,'empirical') for s in S],1) for f in range(5)]
        ref=np.mean(np.concatenate([g(f,s,'empirical') for f in range(5) for s in S])); N=sum(map(len,d))
        b=[sum(d[f][I[k][f]][:,J[k,f]].sum() for f in range(5))/3/N/ref*100 for k in range(1000)]
        cell=np.array([x.mean(0) for x in d])/ref*100; e=sum(x.sum() for x in d)/3/N/ref*100
        out[m]={'pct':e,'ci':np.percentile(b,[2.5,97.5]).tolist(),'wins':int((cell<0).sum()),'cells':cell.tolist()}
        print('  %-4s %+.2f%% [%+.2f,%+.2f] wins %d/15'%(m,e,*out[m]['ci'],out[m]['wins']))
    res[t]=out
print('\nepochs best',{f'{k[0]}:{k[1]}':d['best'] for k,d in D.items()})
print('\nfold seed | val loss: min@ep, ep120, rise% | train loss ep120 | ema min, | ratio/emp final best')
A=[]
for (f,s),d in D.items():
    v=d['loss']['raw']['val'];tr=d['loss']['raw']['train'];e=d['loss']['ema']['val']
    a=(f,s,min(v),d['best']['raw'],v[-1],(v[-1]/min(v)-1)*100,tr[-1],v[-1]-tr[-1],min(e),ratio('final')[f,S.index(s)],ratio('best')[f,S.index(s)]); A.append(a); print(' '.join('%.4g'%x for x in a))
A=np.array(A); lr=np.abs(np.log(A[:,9]))
print('corr |drift final| with val rise %.2f, gap %.2f; signed with gap %.2f'%(np.corrcoef(lr,A[:,5])[0,1],np.corrcoef(lr,A[:,7])[0,1],np.corrcoef(np.log(A[:,9]),A[:,7])[0,1]))
for w in('raw','ema'):
    print('\ncurve',w,'epoch: seedSD, max|off|, median val loss')
    for ep in [1,2,3,5]+list(range(10,121,10)):
        g=lambda k:next(c for c in D[k]['curve'] if c['w']==w and c['epoch']==ep and c['split']=='test' and c['tag']=='curve')['mean']/Z[k]['test_empirical_mean'].mean()
        R=np.array([[g((f,s)) for s in S] for f in range(5)]); print(ep,'%.3f %.2f %.4f'%(sdf(R),np.abs(R-1).max(),np.median([d['loss'][w]['val'][ep-1] for d in D.values()])), 'mean ratio %.2f'%R.mean())
print('\nval vs test ratio corr (final) %.2f'%np.corrcoef(ratio('final','val').ravel(),ratio('final').ravel())[0,1])
# simple fix: scale by validation-fitted factor (true val mean / predicted val mean)
for t in('empirical',)+T:
    c=ratio(t,base=None)/ratio(t,'val',None); raw=ratio(t,base=None); print('val-calibrated mean/true',t,'raw seedSD %.3f -> %.3f; range %.2f-%.2f -> %.2f-%.2f'%(sdf(raw),sdf(c),raw.min(),raw.max(),c.min(),c.max()))
for t in('final','best'):
    print(t,'row concentration: share of excess mean over empirical from top 1%% rows',[round(float((lambda q:np.sort(q)[-len(q)//100:].sum()/q.sum())(Z[k][f'test_{t}_mean']-Z[k]['test_empirical_mean'])),2) for k in D if abs(ratio(t)[k[0],S.index(k[1])]-1)>.15])
(H/'drift_results.json').write_text(json.dumps(res,indent=1))

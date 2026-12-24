"""python baselines.py METHOD THREADS fold... ; see PROTOCOL.md"""
import copy, sys, json, time, warnings; from pathlib import Path; import numpy as np
warnings.filterwarnings('ignore')
H = Path(__file__).resolve().parent; SEEDS = (42, 1042, 2042); LEVELS = (.5, .9, .95, .99); SC = 2.
M, NT = sys.argv[1], int(sys.argv[2])
fwd = {'raw': lambda y: y, 'log': lambda y: np.log1p(y/SC)}
inv = {'raw': lambda z: np.maximum(z, 0), 'log': lambda z: np.maximum(np.expm1(np.minimum(z, 40))*SC, 0)}
# weighted quantile grid, refined in the upper tail
e = np.r_[np.linspace(0, .99, 991), np.linspace(.99, .999, 91)[1:], np.linspace(.999, .9999, 91)[1:], np.linspace(.9999, 1, 11)[1:]]
GU, GW = (e[1:]+e[:-1])/2, np.diff(e)

def pin(y, q, a): d = y-q; return np.maximum(a*d, (a-1)*d)
def score(y, pos, w, fair=False, direct=None, chunk=256):
    """Scores of sum_k w_k delta(pos_k); w: K or n x K. fair: unbiased CRPS for equal-weight draws."""
    P = []
    for s in range(0, len(y), chunk):
        p, yy = pos[s:s+chunk], y[s:s+chunk]; W = np.broadcast_to(w if w.ndim == 1 else w[s:s+chunk], (len(yy), pos.shape[1] if pos.ndim == 2 else len(pos)))
        p = np.broadcast_to(p, W.shape) if pos.ndim == 2 else np.broadcast_to(pos, W.shape)
        if pos.ndim == 2: o = np.argsort(p, 1, kind='stable'); p = np.take_along_axis(p, o, 1); W = np.take_along_axis(W, o, 1)
        c = np.cumsum(W, 1); exx = 2*(W*p*(2*c-W-1)).sum(1)
        if fair: exx = exx*W.shape[1]/(W.shape[1]-1)
        r = {'mean': (W*p).sum(1), 'crps': (np.abs(p-yy[:, None])*W).sum(1)-.5*exx, 'p0': (W*(p <= 0)).sum(1)}
        for a in LEVELS:
            i = np.minimum((c < a-1e-9).sum(1), W.shape[1]-1); r[f'q{int(a*100)}'] = pin(yy, p[np.arange(len(yy)), i], a)
        P.append(r)
    R = {k: np.concatenate([q[k] for q in P]) for k in P[0]}
    if direct:
        for a, q in direct.items(): R[f'q{int(a*100)}'] = pin(y, q, a)
    return R

def qrf(d, c, seed, evs):
    from quantile_forest import RandomForestQuantileRegressor as RF
    t, leaf, mf = c; o = np.argsort(d['y_train'], kind='stable'); X, y = d['x_train'][o], d['y_train'][o].astype(float)
    m = RF(n_estimators=500, min_samples_leaf=leaf, max_features=mf, random_state=seed, n_jobs=NT).fit(X, fwd[t](y))
    L = m.apply(X); out = {}
    for s in evs:
        x, yy = d['x_'+s], d['y_'+s].astype(float); T = m.apply(x); W = np.zeros((len(x), len(y)), np.float32)
        for b in range(L.shape[1]):   # weight 1/|leaf| for every training row in the same leaf
            _, l = np.unique(np.r_[L[:, b], T[:, b]], return_inverse=True); lt, le = l[:len(y)], l[len(y):]
            oo = np.argsort(lt, kind='stable'); st = np.searchsorted(lt[oo], np.arange(l.max()+2)); n = np.diff(st)
            for g in np.unique(le): W[np.ix_(le == g, oo[st[g]:st[g+1]])] += 1/n[g]
        W = W.astype(np.float64)/W.sum(1, keepdims=True, dtype=np.float64); out[s] = score(yy, y, W)
    return out

LQ = np.r_[np.arange(1, 40)/40, .99, .995, .999]
def lgbq(d, c, seed, evs):
    import lightgbm as lgb
    t, lv, mc = c; tr = lgb.Dataset(d['x_train'], fwd[t](d['y_train'].astype(float)), free_raw_data=False); va = lgb.Dataset(d['x_val'], fwd[t](d['y_val'].astype(float)), reference=tr, free_raw_data=False)
    Q = {s: [] for s in evs}
    for a in LQ:
        m = lgb.train(dict(objective='quantile', alpha=a, metric='quantile', learning_rate=.05, num_leaves=lv, min_child_samples=mc, bagging_fraction=.8, bagging_freq=1,
                           feature_fraction=.8, seed=seed, num_threads=NT, verbose=-1, feature_pre_filter=False), tr, 1500, valid_sets=[va], callbacks=[lgb.early_stopping(50, verbose=False)])
        for s in evs: Q[s].append(inv[t](m.predict(d['x_'+s], num_iteration=m.best_iteration)))
    out = {}
    for s in evs:
        q = np.sort(np.stack(Q[s], 1), 1); L0 = np.r_[0, LQ]; q0 = np.c_[np.minimum(q[:, 0], 0)*0+np.where(q[:, 1] <= 0, 0, q[:, 0]), q]
        pos = np.stack([np.interp(GU, L0, r) for r in q0]); g = lambda a: q[:, np.argmin(abs(LQ-a))]
        out[s] = score(d['y_'+s].astype(float), pos, GW, direct={a: g(a) for a in LEVELS})
    return out

def treeff(d, c, seed, evs, K=None):
    from treeffuser import Treeffuser; from gputrees import GPUTrees
    t, reg = c; kw = dict(num_leaves=15, min_child_samples=100, learning_rate=.05) if reg else {}
    m = Treeffuser(seed=seed, n_jobs=NT, **kw); m.fit(d['x_train'].astype(np.float64), fwd[t](d['y_train'].astype(np.float64)))
    sm = m.score_model if hasattr(m, 'score_model') else m._score_model; sm.models = [GPUTrees(q) for q in sm.models]  # same sampler, tree inference on GPU
    out = {}
    for s in evs:
        k = K or (500 if s == 'val' else 1000)
        for q in sm.models: q.tile = len(d['x_'+s])
        z = np.asarray(m.sample(d['x_'+s].astype(np.float64), k, seed=seed, n_parallel=k)); z = z.reshape(k, -1).T
        out[s] = score(d['y_'+s].astype(float), inv[t](z), np.full(k, 1/k), fair=True)
    return out

def tabpfn(d, c, seed, evs):
    import torch; from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion
    t, = c; m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device='cuda', random_state=seed, ignore_pretraining_limits=True)
    m.fit(d['x_train'], fwd[t](d['y_train'].astype(np.float64))); out = {}
    for s in evs:
        P, D = [], {a: [] for a in LEVELS}
        for i in range(0, len(d['x_'+s]), 1500):
            f = m.predict(d['x_'+s][i:i+1500], output_type='full'); lo, cr = f['logits'].float().cpu(), copy.deepcopy(f['criterion']).cpu()
            P.append(np.stack([cr.icdf(lo, float(u)).numpy() for u in GU], 1))
            for a in LEVELS: D[a].append(inv[t](cr.icdf(lo, a).numpy()))
        out[s] = score(d['y_'+s].astype(float), inv[t](np.concatenate(P).astype(np.float64)), GW, direct={a: np.concatenate(v) for a, v in D.items()})
    return out

GRID = {'qrf': (qrf, [(t, l, f) for t in fwd for l in (10, 20, 40, 80, 160) for f in (1/3, 1.)]),
        'lgbq': (lgbq, [(t, l, c) for t in fwd for l in (7, 15, 31) for c in (50, 200)]),
        'treeffuser': (treeff, [(t, r) for t in fwd for r in (0, 1)]), 'tabpfn': (tabpfn, [(t,) for t in fwd])}
def run(fold):
    fn, grid = GRID[M]; d = dict(np.load(H/f'data/fold{fold}.npz')); out = H/'runs'; out.mkdir(exist_ok=True); f = out/f'{M}_fold{fold}'
    if f.with_suffix('.json').exists(): return
    t0 = time.time(); val = []
    for c in grid:
        r = fn(d, c, 42, ['val'])['val']; val.append({'config': c, **{k: float(v.mean()) for k, v in r.items()}}); print(M, fold, c, 'val crps %.2f mean %.0f' % (r['crps'].mean(), r['mean'].mean()), round(time.time()-t0), 's', flush=True)
    best = grid[int(np.argmin([v['crps'] for v in val]))]; rows = {}
    for sd in SEEDS:
        for s, r in fn(d, best, sd, ['test'] if M == 'treeffuser' else ['val', 'test']).items(): rows.update({f'{sd}_{s}_{k}': v for k, v in r.items()})
    np.savez_compressed(f.with_suffix('.npz'), y_test=d['y_test'], **rows)
    f.with_suffix('.json').write_text(json.dumps({'best': best, 'val': val, 'sec': time.time()-t0})); print('DONE', M, fold, best, round(time.time()-t0), 's', flush=True)
if __name__ == '__main__':
    for a in sys.argv[3:]: run(int(a))

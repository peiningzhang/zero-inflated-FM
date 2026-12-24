"""Exact GPU inference for a LightGBM regressor with numeric splits; drop-in for .predict in Treeffuser's score model."""
import numpy as np, torch
class GPUTrees:
    def __init__(s, model, chunk=60000, tile=None):
        s.tile = tile
        d = model.booster_.dump_model(); s.chunk = chunk; s.n_estimators_ = model.n_estimators_
        F, TH, L, R, V, s.root, s.depth = [], [], [], [], [], [], 0
        def add(n, dep):
            i = len(F); F.append(0); TH.append(np.inf); L.append(i); R.append(i); V.append(0.); s.depth = max(s.depth, dep)
            if 'leaf_value' in n and 'split_feature' not in n: V[i] = n['leaf_value']
            else:
                assert n['decision_type'] == '<=' and n['missing_type'] == 'None', n
                F[i], TH[i] = n['split_feature'], n['threshold']; L[i] = add(n['left_child'], dep+1); R[i] = add(n['right_child'], dep+1)
            return i
        for t in d['tree_info']: s.root.append(add(t['tree_structure'], 0))
        s.yth = np.unique([h for f, h, l, i in zip(F, TH, L, range(len(F))) if f == 0 and l != i])
        c = lambda a, t: torch.tensor(a, dtype=t, device='cuda')
        s.F, s.TH, s.V, s.root = c(F, torch.long), c(TH, torch.float64), c(V, torch.float64), c(s.root, torch.long); s.C = torch.stack([c(R, torch.long), c(L, torch.long)], 1).reshape(-1)
    def predict(s, X, num_threads=None):
        # score is piecewise constant in y (column 0): tabulate it per distinct (x, t) and y interval when that is cheaper
        n = s.tile; th = s.yth
        if n and len(X) > n*(len(th)+1):
            assert len(X) % n == 0 and np.array_equal(X[:n, 1:], X[-n:, 1:]) and np.array_equal(X[:n, 1:], X[n:2*n, 1:])
            u, inv = np.unique(X[:n, 1:], axis=0, return_inverse=True); inv = inv.reshape(-1); rep = np.r_[th, np.inf]
            T = s.walk(np.c_[np.tile(rep, len(u)), np.repeat(u, len(rep), 0)]).reshape(len(u), len(rep))
            return T[np.tile(inv, len(X)//n), np.searchsorted(th, X[:, 0], side='left')]
        return s.walk(X)
    @torch.no_grad()
    def walk(s, X):
        out = []
        for i in range(0, len(X), s.chunk):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i+s.chunk], dtype=np.float64)).cuda(); n = s.root.expand(len(x), -1)
            for _ in range(s.depth): n = s.C[2*n+(x.gather(1, s.F[n]) <= s.TH[n]).long()]
            out.append(s.V[n].sum(1))
        return torch.cat(out).cpu().numpy()

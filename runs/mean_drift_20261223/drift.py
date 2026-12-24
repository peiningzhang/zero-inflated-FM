"""Replay October MEPS flows, snapshot every epoch, relate validation loss to mean drift. See PROTOCOL.md."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path('/shared/healthinfolab/phz24002/Zero-inflated-FM'); OLD = ROOT/'runs/residual_cv_20261015'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(OLD)]
import cv_pipeline as cv
import run_residual_validation_k as rv
from src.zifm.flow import gate_prob_zero, integrate_velocity

GRID = [1, 2, 3, 5] + list(range(10, 121, 5))
LEVELS = (.5, .9, .95, .99)

class EMA:
    def __init__(s, model): s.n = 0; s.w = {k: v.detach().clone() for k, v in model.state_dict().items()}
    @torch.no_grad()
    def update(s, model):
        s.n += 1; d = min(.999, (1+s.n)/(10+s.n))
        for k, v in model.state_dict().items(): s.w[k].mul_(d).add_(v, alpha=1-d)

class EMAAdam(torch.optim.Adam):  # identical Adam step, then EMA update (no RNG use)
    def step(self, *a, **k):
        r = super().step(*a, **k); self.ema.update(self.model); return r

@torch.no_grad()
def fixed_loss(vel, x, r, m=64, seed=7):
    """CFM loss on a fixed bank of noise and stratified times."""
    g = torch.Generator(device=x.device).manual_seed(seed); tot = 0.
    for j in range(m):
        t = (j+torch.rand(len(r), device=x.device, generator=g))/m
        e = torch.randn(r.shape, device=x.device, generator=g)
        tv = t[:, None]; tot += (vel(t, tv*r+(1-tv)*e, x)-(r-e)).pow(2).mean().item()
    return tot/m

def score(y, p0, pos, w):
    """Exact scores of p0*delta_0 + (1-p0)*sum_k w_k*delta(pos_k). pos: n x K, w: K, sums to 1."""
    o = np.argsort(pos, 1, kind='stable'); pos = np.take_along_axis(pos, o, 1); W = w[o]; n = len(pos)
    c = np.cumsum(W, 1); m = (W*pos).sum(1); g = 1-p0
    exx = 2*p0*g*m+g**2*2*(W*pos*(2*c-W-1)).sum(1)
    out = {'mean': g*m, 'crps': p0*y+g*(np.abs(pos-y[:, None])*W).sum(1)-.5*exx}
    for a in LEVELS:
        u = np.where(a > p0, (a-p0)/np.maximum(g, 1e-12), 0.)
        i = np.minimum((c < u[:, None]).sum(1), pos.shape[1]-1)
        q = np.where(u <= 0, 0., pos[np.arange(n), i]); d = y-q
        out[f'q{int(a*100)}'] = np.maximum(a*d, (a-1)*d)
    return out

@torch.no_grad()
def evaluate(vel, head, x, y, p0, scale, K, resid=None):
    if resid is None:
        src = np.linspace(-5.5, 5.5, K); w = np.exp(-src**2/2); w /= w.sum(); chunk = 2048
    else:
        src = resid; K = len(src); w = np.full(K, 1/K); chunk = 128
    st = torch.tensor(src, dtype=torch.float32, device=x.device); parts, rm, rs = [], [], []
    for s in range(0, len(x), chunk):
        xb = x[s:s+chunk]; xr = xb.repeat_interleave(K, 0); e = st.repeat(len(xb))[:, None]
        r = integrate_velocity(vel, xr, e, 50)[0] if resid is None else e
        mu, sg = (h.repeat_interleave(K, 0) for h in head(xb))
        pos = rv.residual_to_y(r, mu, sg, scale).clamp(min=0).view(-1, K).cpu().numpy().astype(np.float64)
        r = r.view(-1, K).cpu().numpy().astype(np.float64); m = r@w; rm.append(m); rs.append(np.sqrt((r-m[:, None])**2@w))
        parts.append(score(y[s:s+chunk], p0[s:s+chunk], pos, w))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, np.concatenate(rm), np.concatenate(rs)

def run(fold, seed):
    t0 = time.time(); dev = torch.device('cuda'); name = f'fold{fold}_seed{seed}'; out = HERE/'runs'/name
    if (out/'done.json').exists(): return
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT/'configs/branches/cond_residual_meps.yaml').read_text())
    hid, scale, lr = int(cfg['hidden']), float(cfg['tail_scale']), float(cfg['lr'])
    torch.manual_seed(seed)
    splits, xd, idx = cv.cv_split(fold)
    old_idx = np.load(OLD/'runs'/name/'row_index.npz')
    assert all(np.array_equal(idx[k], old_idx[k]) for k in idx)
    loader = cv.make_loader(*splits['train'], int(cfg['batch_size']), shuffle=True)
    gate = cv.ZeroGateMLP(xd, hid).to(dev); vel = cv.VelocityMLP(xd, hid).to(dev); head = cv.CondLogMomentHead(xd, hid).to(dev)
    om = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(int(cfg['moment_epochs'])): cv.train_moment_head(head, loader, om, dev, scale)
    og = torch.optim.Adam(gate.parameters(), lr=lr)
    ov = EMAAdam(vel.parameters(), lr=lr); ov.model = vel; ov.ema = EMA(vel)
    snaps, tl = {'raw': [], 'ema': []}, []
    for ep in range(int(cfg['epochs'])):
        tl.append(cv.train_epoch_cond_residual(gate, vel, head, loader, og, ov, dev, scale)['cfm_loss'])
        snaps['raw'].append({k: v.detach().clone() for k, v in vel.state_dict().items()})
        snaps['ema'].append({k: v.clone() for k, v in ov.ema.w.items()})
    ck = torch.load(OLD/'runs'/name/'checkpoint.pt', map_location=dev, weights_only=False)
    diff = max(float((ck[p][k]-v).abs().max()) for p, m in (('gate', gate), ('velocity', vel), ('moment', head)) for k, v in m.state_dict().items())
    print(name, 'max weight diff vs October', diff, 'train sec', round(time.time()-t0, 1), flush=True)
    assert diff == 0, 'replay is not exact'
    for m in (gate, vel, head): m.eval().requires_grad_(False)
    probe = copy.deepcopy(vel)
    cal = cv.GateCalibration.load(OLD/'runs'/name/'gate_calibration.json')
    pos = {}
    for s in ('train', 'val'):
        x, y = splits[s]; i = y > 0; x, y = (torch.from_numpy(a[i]).to(dev) for a in (x, y)); y = y.reshape(-1, 1)
        with torch.no_grad(): mu, sg = head(x)
        pos[s] = (x, (torch.log1p(y/scale)-mu)/sg)
    loss = {w: {s: [] for s in pos} for w in snaps}
    for w in snaps:
        for sd in snaps[w]:
            probe.load_state_dict(sd)
            for s in pos: loss[w][s].append(fixed_loss(probe, *pos[s], m=64 if s == 'val' else 16))
    best = {w: int(np.argmin(loss[w]['val']))+1 for w in snaps}
    t1 = time.time()
    resid = np.load(OLD/'runs'/name/'train_positive_residuals_sorted.npy')
    ev = {s: (torch.from_numpy(splits[s][0]).to(dev), splits[s][1].astype(np.float64).reshape(-1)) for s in ('val', 'test')}
    p0 = {s: gate_prob_zero(gate, ev[s][0], cal).cpu().numpy().astype(np.float64) for s in ev}
    rows, curve = {}, []
    def do(tag, w, ep, k, keep):
        for s in ev:
            if w != 'empirical': probe.load_state_dict(snaps[w][ep-1])
            sc, rm, rs = evaluate(probe, head, ev[s][0], ev[s][1], p0[s], scale, k, resid if w == 'empirical' else None)
            rec = {'tag': tag, 'w': w, 'epoch': ep, 'split': s, 'ratio': sc['mean'].mean()/ev[s][1].mean(),
                   'mae': np.abs(sc['mean']-ev[s][1]).mean(), 'r_mean': float(rm.mean()), 'r_sd': float(rs.mean()),
                   'top1pct_rows_share': float(np.sort(sc['mean'])[-len(sc['mean'])//100:].sum()/sc['mean'].sum()),
                   **{m: v.mean() for m, v in sc.items()}}
            curve.append({a: (b if isinstance(b, (str, int)) else float(b)) for a, b in rec.items()})
            if keep:
                for m, v in sc.items(): rows[f'{s}_{tag}_{m}'] = v
    do('empirical', 'empirical', 0, 401, True)
    for tag, w, ep in (('final', 'raw', 120), ('best', 'raw', best['raw']), ('ema_final', 'ema', 120), ('ema_best', 'ema', best['ema'])):
        do(tag, w, ep, 401, True)
    for w in snaps:
        for ep in GRID: do('curve', w, ep, 161, False)
    old = [np.load(OLD/'runs'/name/f'test_seed{q}_row_scores.npz') for q in cv.TEST_SEEDS]
    chk = {f'{m}_{k}': [float(rows[f'test_{t}_{n}'].mean()), float(np.mean([o[f'{m}_{k}'].mean() for o in old]))]
           for m, t in (('flow', 'final'), ('empirical', 'empirical')) for k, n in (('mean', 'mean'), ('crps', 'crps'), ('pinball_q99', 'q99'))}
    np.savez_compressed(out/'rows.npz', y_val=ev['val'][1], y_test=ev['test'][1], **rows)
    torch.save({'best': best, 'raw_best': snaps['raw'][best['raw']-1], 'ema_best': snaps['ema'][best['ema']-1], 'ema_final': snaps['ema'][-1]}, out/'velocity_variants.pt')
    (out/'done.json').write_text(json.dumps({'fold': fold, 'seed': seed, 'weight_diff': diff, 'best': best, 'loss': loss, 'train_loss_running': tl,
                                             'curve': curve, 'evaluator_check_new_old': chk, 'sec': time.time()-t0}))
    print('DONE', name, best, chk, 'eval sec', round(time.time()-t1, 1), 'total', round(time.time()-t0, 1), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('jobs', nargs='+', help='fold:seed'); a = ap.parse_args()
    torch.set_num_threads(2)
    for j in a.jobs: run(*map(int, j.split(':')))

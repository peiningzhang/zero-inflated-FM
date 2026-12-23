"""Frozen CR versus train-fitted Gaussian/empirical residuals; no model training.

K-robustness variant (2026-10-15): identical protocol to validation_2026-10-09
except the number of draws per row K (--k) and a row chunk scaled as 512*200//K
so that per-chunk sample count, and thus GPU memory, matches the original run."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import ndtr
from scipy.stats import wasserstein_distance
import torch
import yaml

ROOT = Path('/shared/healthinfolab/phz24002/Zero-inflated-FM')
sys.path.insert(0, str(ROOT))
from src.data.loaders import load_dataset
from src.zifm.cond_residual import load_cond_residual_ckpt, residual_to_y, sample_cond_residual_multi
from src.zifm.flow import gate_prob_zero, integrate_velocity
from src.zifm.gate_calibration import GateCalibration
from src.metrics.probabilistic import sample_crps

METHODS = ('flow', 'gaussian', 'empirical')
LEVELS = (0.5, 0.9, 0.95, 0.99)

def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def row_scores(y, samples):
    s = np.asarray(samples, dtype=np.float64)
    assert np.isfinite(s).all() and (s >= 0).all()
    k = s.shape[1]
    ordered = np.sort(s, axis=1)
    coef = 2 * np.arange(k) - k + 1
    crps = np.abs(s - y[:, None]).mean(1) - ordered @ coef / (k * k)
    q = np.quantile(s, LEVELS, axis=1).T
    out = {'crps': crps, 'mean': s.mean(1)}
    for j, alpha in enumerate(LEVELS):
        d = y - q[:, j]
        out[f'pinball_q{int(alpha*100)}'] = np.maximum(alpha*d, (alpha-1)*d)
    return out

def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def fit_residuals(moment, x, y, scale, device):
    ids = np.flatnonzero(y > 0)
    rows = []
    for start in range(0, len(ids), 1024):
        idx = ids[start:start+1024]
        xt = torch.from_numpy(x[idx]).to(device)
        yt = torch.from_numpy(y[idx]).to(device).reshape(-1, 1)
        mu, sigma = moment(xt)
        rows.append(((torch.log1p(yt/scale)-mu)/sigma).cpu().numpy().reshape(-1))
    r = np.concatenate(rows)
    assert np.isfinite(r).all() and len(r) > 1
    return np.sort(r), float(r.mean()), float(r.std(ddof=0))

@torch.no_grad()
def draw_chunk(bundle, xb, p0, k, steps, sorted_r, rm, rs):
    gate, velocity, moment, scale, rscale = bundle
    xr = xb.repeat_interleave(k, dim=0)
    pr = p0.repeat_interleave(k)
    zero = torch.rand_like(pr) < pr
    mu, sigma = moment(xr)
    eps = torch.randn(xr.shape[0], 1, device=xr.device)
    flow_r, _ = integrate_velocity(velocity, xr, eps, steps)
    # Quantile coupling shares the same Gaussian source noise across methods.
    u = ndtr(eps.cpu().numpy().reshape(-1).astype(np.float64))
    idx = np.minimum((u * len(sorted_r)).astype(np.int64), len(sorted_r)-1)
    emp_r = torch.from_numpy(sorted_r[idx]).to(xr.device).reshape(-1,1)
    residuals = (flow_r, rm + rs*eps, emp_r)
    result = {}
    positive = {}
    for name, r in zip(METHODS, residuals):
        yp = residual_to_y(r, mu, sigma, scale, r_tail_scale=rscale).clamp(min=0)
        ys = torch.where(zero[:,None], torch.zeros_like(yp), yp)
        result[name] = ys.reshape(len(xb),k).cpu().numpy()
        positive[name] = yp.reshape(len(xb),k).cpu().numpy()
    return result, positive, zero.reshape(len(xb),k).cpu().numpy()

@torch.no_grad()
def evaluate(bundle, cal, x, y, sorted_r, rm, rs, seed, split, out_dir, device, k=200, steps=50):
    chunk = max(1, 512*200//k)
    seed_all(seed)
    xt = torch.from_numpy(x).to(device)
    p0 = gate_prob_zero(bundle[0],xt,cal)
    chunks = {m: {} for m in METHODS}
    pos_chunks = {m: {} for m in METHODS}
    pooled = {m: [] for m in METHODS}
    clamp_n = {m: 0 for m in METHODS}
    gate_zero_n = 0
    started = time.perf_counter()
    for start in range(0,len(y),chunk):
        end = min(start+chunk,len(y))
        samples, positives, zero = draw_chunk(bundle,xt[start:end],p0[start:end],k,steps,sorted_r,rm,rs)
        gate_zero_n += int(zero.sum())
        yp = y[start:end]
        for name in METHODS:
            s = samples[name]
            full = row_scores(yp,s)
            for key,value in full.items():
                chunks[name].setdefault(key,[]).append(value)
            ids = yp > 0
            if ids.any():
                ps = row_scores(yp[ids], positives[name][ids])
                for key,value in ps.items():
                    pos_chunks[name].setdefault(key,[]).append(value)
            pooled[name].append(s[s > 0])
            clamp_n[name] += int((positives[name] <= 0).sum())
        if start == 0:
            reference = sample_crps(yp[:8],samples['flow'][:8])
            assert abs(reference-full_crps(samples['flow'][:8],yp[:8])) < 1e-7*max(1,abs(reference))
        if (start//chunk) % 40 == 0:
            print(f'{split} seed={seed}: {end}/{len(y)} rows',flush=True)
    metrics = {}
    payload = {'y':y, 'p0':p0.cpu().numpy()}
    true_pos = y[y > 0]
    for name in METHODS:
        rows = {key:np.concatenate(val) for key,val in chunks[name].items()}
        prows = {key:np.concatenate(val) for key,val in pos_chunks[name].items()}
        metrics[name] = {key:float(value.mean()) for key,value in rows.items() if key != 'mean'}
        metrics[name]['rmse'] = float(np.sqrt(np.mean((rows['mean']-y)**2)))
        metrics[name]['mae'] = float(np.mean(np.abs(rows['mean']-y)))
        for key,value in prows.items():
            if key != 'mean':
                metrics[name]['positive_component_'+key] = float(value.mean())
        sp = np.concatenate(pooled[name])
        metrics[name]['positive_w1_pooled'] = float(wasserstein_distance(true_pos,sp))
        metrics[name]['tail_quantile_error_pooled'] = float(np.mean(np.abs(np.quantile(sp,[.9,.95,.99])-np.quantile(true_pos,[.9,.95,.99]))))
        metrics[name]['positive_path_clipped_zero_fraction'] = clamp_n[name]/(len(y)*k)
        for key,value in rows.items():
            payload[name+'_'+key] = value.astype(np.float64)
        for key,value in prows.items():
            payload[name+'_positive_component_'+key] = value.astype(np.float64)
    result = {'split':split,'seed':seed,'n':len(y),'n_positive':int((y>0).sum()),'k':k,'steps':steps,
              'wall_sec':time.perf_counter()-started,'shared_gate_zero_fraction':gate_zero_n/(len(y)*k),'metrics':metrics}
    np.savez_compressed(out_dir/f'{split}_seed{seed}_row_scores.npz',**payload)
    dump(out_dir/f'{split}_seed{seed}.json',result)
    print(json.dumps({'split':split,'seed':seed,'metrics':metrics}),flush=True)
    return result

def full_crps(samples,y):
    return row_scores(y,samples)['crps'].mean()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',choices=('meps','fremtpl2'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--k',type=int,default=1000)
    args=ap.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.is_available(), 'Run on allocated GPU node'
    device=torch.device('cuda')
    out=args.out/args.dataset
    out.mkdir(parents=True,exist_ok=True)
    cfg_path=ROOT/f'configs/branches/cond_residual_{args.dataset}.yaml'
    cfg=yaml.safe_load(cfg_path.read_text())
    loaded=load_dataset(cfg)
    splits=loaded['splits']
    run=ROOT/cfg['run_dir']
    ckpt=run/'checkpoint.pt'
    gate,velocity,moment,meta=load_cond_residual_ckpt(ckpt,device,hidden=cfg.get('hidden',256))
    gate.eval(); velocity.eval(); moment.eval()
    for model in (gate,velocity,moment):
        for param in model.parameters(): param.requires_grad_(False)
    scale=float(meta.get('tail_scale',cfg.get('tail_scale',2.0)))
    rscale=float(meta.get('inference_r_tail_scale',1.0))
    cal=GateCalibration.load(run/'gate_calibration.json')
    bundle=(gate,velocity,moment,scale,rscale)
    xtrain,ytrain=splits['train']
    r,rm,rs=fit_residuals(moment,xtrain,ytrain,scale,device)
    np.save(out/'train_positive_residuals_sorted.npy',r)
    manifest={'dataset':args.dataset,'created_unix':time.time(),'root':str(ROOT),'config':cfg,'checkpoint':str(ckpt),
              'checkpoint_sha256':file_hash(ckpt),'config_sha256':file_hash(cfg_path),'calibration_sha256':file_hash(run/'gate_calibration.json'),
              'script_sha256':file_hash(Path(__file__)),'sources':{p:file_hash(ROOT/p) for p in ('src/zifm/cond_residual.py','src/zifm/flow.py','src/data/loaders.py')},
              'split_hashes':{s:{'x':array_hash(x),'y':array_hash(y),'n':len(y),'n_positive':int((y>0).sum())} for s,(x,y) in splits.items()},
              'residual_fit':{'n':len(r),'mean':rm,'std_mle':rs,'quantiles':np.quantile(r,[0,.01,.5,.99,1]).tolist()},
              'scale':scale,'r_tail_scale':rscale,'k':args.k,'steps':50,'seeds':[42,142,242,342,442],
              'selection':'none; residual parameters train-only; validation diagnostic only',
              'support':'same expm1 inversion and clamp(min=0) as frozen CR',
              'coupling':'identical Bernoulli uniforms and Gaussian source; empirical uses Phi(source)',
              'host':os.uname().nodename,'torch':torch.__version__,'gpu':torch.cuda.get_device_name()}
    # Verify our flow branch against the repository sampler before full evaluation.
    xp=torch.from_numpy(splits['test'][0][:16]).to(device)
    seed_all(42)
    ref,pref=sample_cond_residual_multi(gate,velocity,moment,xp,200,50,scale,cal,r_tail_scale=rscale)
    seed_all(42)
    pp=gate_prob_zero(gate,xp,cal)
    own,_,_=draw_chunk(bundle,xp,pp,200,50,r,rm,rs)
    parity=float(np.max(np.abs(ref-own['flow'])))
    assert parity == 0, f'Native sampler parity failed: {parity}'
    manifest['native_sampler_max_abs_diff']=parity
    dump(out/'manifest.json',manifest)
    results=[]
    for split,seeds in [('val',[42]),('test',[42,142,242,342,442])]:
        x,y=splits[split]
        for seed in seeds:
            target=out/f'{split}_seed{seed}.json'
            if target.exists():
                results.append(json.loads(target.read_text()))
                continue
            results.append(evaluate(bundle,cal,x,y,r,rm,rs,seed,split,out,device,k=args.k))
    summary={}
    tests=[z for z in results if z['split']=='test']
    for m in METHODS:
        summary[m]={key:{'mean':float(np.mean([z['metrics'][m][key] for z in tests])),
                        'std_sampling':float(np.std([z['metrics'][m][key] for z in tests],ddof=1))}
                    for key in tests[0]['metrics'][m]}
    paired={m:{key:{'mean_flow_minus_baseline':float(np.mean([z['metrics']['flow'][key]-z['metrics'][m][key] for z in tests])),
                    'flow_improvement_percent':100*(summary[m][key]['mean']-summary['flow'][key]['mean'])/summary[m][key]['mean'] if summary[m][key]['mean'] else None}
               for key in summary['flow'] if 'fraction' not in key} for m in ('gaussian','empirical')}
    assert file_hash(ckpt)==manifest['checkpoint_sha256']
    dump(out/'summary.json',{'dataset':args.dataset,'k':args.k,'n_test_seeds':len(tests),'metrics':summary,'paired_comparisons':paired,
                             'native_sampler_max_abs_diff':parity,'checkpoint_unchanged':True})
    print('COMPLETE '+args.dataset,flush=True)

if __name__=='__main__':
    main()

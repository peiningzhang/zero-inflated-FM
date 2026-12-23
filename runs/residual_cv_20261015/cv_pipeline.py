"""MEPS cross-fitting of the frozen-component residual comparison (2026-10-15).

For one (fold, train_seed) this script
  1. builds the split: fold `f` of a fixed 5-fold partition of all MEPS rows is the test set,
     15% of all rows (drawn from the remaining folds) is validation, the rest is training;
     `--fold orig` instead reproduces the original seed-42 70/15/15 split;
  2. trains the conditional-residual model exactly as scripts/train_cond_residual_zifm.py
     (same config, same functions, same order of RNG use);
  3. fits the gate calibration on validation exactly as scripts/fit_gate_calibration.py;
  4. reloads the saved checkpoint and runs the residual comparison with the unchanged
     `evaluate` from run_residual_validation_k.py (Flow / Gaussian / empirical, K draws,
     sampling seeds 42..442, validation seed 42).
No hyperparameter is tuned; the config is configs/branches/cond_residual_meps.yaml.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml
from sklearn.model_selection import KFold, train_test_split

ROOT = Path('/shared/healthinfolab/phz24002/Zero-inflated-FM')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from src.data.meps import FEATURES, TARGET, build_preprocessor, load_meps_frame, prepare_meps_arrays
from src.data.synthetic import make_loader, zero_rate
from src.models.mlp import VelocityMLP, ZeroGateMLP
from src.zifm.cond_residual import (CondLogMomentHead, CondResidualMeta, load_cond_residual_ckpt,
                                    save_cond_residual_ckpt, train_epoch_cond_residual, train_moment_head)
from src.zifm.gate_calibration import GateCalibration, fit_gate_calibrators
import run_residual_validation_k as rv

N_FOLDS = 5
FOLD_SEED = 20261015
VAL_FRAC = 0.15
TEST_SEEDS = (42, 142, 242, 342, 442)


def cv_split(fold: int):
    df = load_meps_frame()
    y = df[TARGET].to_numpy(dtype=np.float32)
    x_df = df[FEATURES]
    rows = np.arange(len(df))
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    rest, test = list(kf.split(rows))[fold]
    train, val = train_test_split(rest, test_size=VAL_FRAC*len(rows)/len(rest), random_state=FOLD_SEED+fold)
    pre = build_preprocessor()
    x_train = pre.fit_transform(x_df.iloc[train]).astype(np.float32)
    splits = {'train': (x_train, y[train]),
              'val': (pre.transform(x_df.iloc[val]).astype(np.float32), y[val]),
              'test': (pre.transform(x_df.iloc[test]).astype(np.float32), y[test])}
    return splits, x_train.shape[1], {'train': train, 'val': val, 'test': test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', required=True, help="0..4 or 'orig'")
    ap.add_argument('--train-seed', type=int, required=True)
    ap.add_argument('--k', type=int, default=1000)
    ap.add_argument('--out', type=Path, default=HERE)
    args = ap.parse_args()
    assert torch.cuda.is_available(), 'Run on allocated GPU node'
    device = torch.device('cuda')
    torch.set_num_threads(4)
    cfg_path = ROOT/'configs/branches/cond_residual_meps.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    name = f'fold{args.fold}_seed{args.train_seed}' if args.fold != 'orig' else f'orig_seed{args.train_seed}'
    out = args.out/'runs'/name
    out.mkdir(parents=True, exist_ok=True)
    if (out/'done.json').exists():
        print('already done', name); return
    cfg = {**cfg, 'seed': args.train_seed, 'run_dir': str(out)}

    # --- training: mirrors scripts/train_cond_residual_zifm.py ---
    torch.manual_seed(args.train_seed)
    if args.fold == 'orig':
        data = prepare_meps_arrays(seed=42)
        splits = {k: data[k] for k in ('train', 'val', 'test')}
        x_dim, idx = data['x_dim'], None
    else:
        splits, x_dim, idx = cv_split(int(args.fold))
        np.savez(out/'row_index.npz', **idx)
    (out/'config.yaml').write_text(yaml.dump(cfg))
    hidden, scale, lr = int(cfg['hidden']), float(cfg['tail_scale']), float(cfg['lr'])
    started = time.perf_counter()
    loader = make_loader(*splits['train'], int(cfg['batch_size']), shuffle=True)
    gate = ZeroGateMLP(x_dim, hidden).to(device)
    velocity = VelocityMLP(x_dim, hidden).to(device)
    moment = CondLogMomentHead(x_dim, hidden).to(device)
    opt_m = torch.optim.Adam(moment.parameters(), lr=lr)
    mh = [{'epoch': ep, 'moment_loss': train_moment_head(moment, loader, opt_m, device, scale)}
          for ep in range(1, int(cfg['moment_epochs'])+1)]
    opt_g = torch.optim.Adam(gate.parameters(), lr=lr)
    opt_v = torch.optim.Adam(velocity.parameters(), lr=lr)
    history = []
    for ep in range(1, int(cfg['epochs'])+1):
        stats = train_epoch_cond_residual(gate, velocity, moment, loader, opt_g, opt_v, device, scale,
                                          lambda_gate=float(cfg['lambda_gate']), lambda_cfm=float(cfg['lambda_cfm']))
        stats['epoch'] = ep
        history.append(stats)
    ckpt = out/'checkpoint.pt'
    save_cond_residual_ckpt(ckpt, gate, velocity, moment, x_dim, CondResidualMeta(tail_scale=scale, moment_epochs=int(cfg['moment_epochs'])))
    train_sec = time.perf_counter()-started
    (out/'train_meta.json').write_text(json.dumps({'moment_history': mh, 'history': history,
                                                   'train_zero_rate': zero_rate(splits['train'][1]), 'train_sec': train_sec}, indent=2))

    # --- reload exactly as the evaluation does ---
    gate, velocity, moment, meta = load_cond_residual_ckpt(ckpt, device, hidden=hidden)
    gate.eval(); velocity.eval(); moment.eval()
    for model in (gate, velocity, moment):
        for p in model.parameters(): p.requires_grad_(False)

    # --- gate calibration: mirrors scripts/fit_gate_calibration.py ---
    x_val, y_val = splits['val']
    with torch.no_grad():
        logits = gate(torch.from_numpy(x_val).to(device)).cpu().numpy()
    labels = (y_val <= 0).astype(np.float32)
    calres = fit_gate_calibrators(logits, labels)
    calres['chosen'].save(out/'gate_calibration.json')
    (out/'gate_calibration_report.json').write_text(json.dumps({'chosen_method': calres['chosen'].method, 'brier': calres['brier'],
                                                                'n_val': int(len(labels)), 'val_zero_rate': float(labels.mean())}, indent=2))
    cal = GateCalibration.load(out/'gate_calibration.json')

    # --- frozen residual comparison: unchanged evaluate() ---
    scale = float(meta.get('tail_scale', scale)); rscale = float(meta.get('inference_r_tail_scale', 1.0))
    bundle = (gate, velocity, moment, scale, rscale)
    r, rm, rs = rv.fit_residuals(moment, *splits['train'], scale, device)
    np.save(out/'train_positive_residuals_sorted.npy', r)
    sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    manifest = {'name': name, 'fold': args.fold, 'train_seed': args.train_seed, 'k': args.k, 'n_folds': N_FOLDS,
                'fold_seed': FOLD_SEED, 'val_frac': VAL_FRAC, 'config': cfg, 'config_sha256': rv.file_hash(cfg_path),
                'script_sha256': rv.file_hash(Path(__file__)), 'eval_script_sha256': rv.file_hash(HERE/'run_residual_validation_k.py'),
                'checkpoint_sha256': rv.file_hash(ckpt), 'train_sec': train_sec,
                'split_hashes': {s: {'x': sha(x), 'y': sha(y), 'n': len(y), 'n_positive': int((y > 0).sum())} for s, (x, y) in splits.items()},
                'residual_fit': {'n': len(r), 'mean': rm, 'std_mle': rs}, 'scale': scale, 'r_tail_scale': rscale,
                'gate_calibration': calres['chosen'].method, 'host': os.uname().nodename, 'torch': torch.__version__,
                'gpu': torch.cuda.get_device_name()}
    rv.dump(out/'manifest.json', manifest)
    results = []
    for split, seeds in [('val', [42]), ('test', list(TEST_SEEDS))]:
        x, y = splits[split]
        for seed in seeds:
            results.append(rv.evaluate(bundle, cal, x, y, r, rm, rs, seed, split, out, device, k=args.k))
    tests = [z for z in results if z['split'] == 'test']
    summary = {m: {key: {'mean': float(np.mean([z['metrics'][m][key] for z in tests])),
                         'std_sampling': float(np.std([z['metrics'][m][key] for z in tests], ddof=1))}
                   for key in tests[0]['metrics'][m]} for m in rv.METHODS}
    assert rv.file_hash(ckpt) == manifest['checkpoint_sha256']
    rv.dump(out/'summary.json', {'name': name, 'k': args.k, 'metrics': summary})
    rv.dump(out/'done.json', {'complete': True, 'unix': time.time()})
    print('COMPLETE', name, flush=True)


if __name__ == '__main__':
    main()

"""Aggregate SolvGNN OOF predictions only after fold convergence checks."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
import run_solvgnn as runner

BASE = ROOT / 'runs/oof_reference_20261209/solvgnn'
EXT = ROOT / 'runs/oof_reference_20261209/solvgnn_extended'
AUDIT = ROOT / 'runs/oof_reference_20261209/solvgnn_convergence/summary.json'
VAL_BASE = ROOT / 'runs/oof_reference_20261209/solvgnn_validation_base'
OUT = ROOT / 'runs/oof_reference_20261209/solvgnn_converged_comparison'
NEEDS = set()


def gather(seed, stage, population):
    pieces = []
    for fold in range(5):
        tag = f'seed{seed}_{stage}_fold{fold}'
        path = (EXT if (seed,stage,fold) in NEEDS else BASE) / tag
        if not (path/'metrics.json').exists():
            raise FileNotFoundError(str(path/'metrics.json'))
        info = json.loads((path/'metrics.json').read_text())
        if info.get('status') != 'complete' or info.get('smoke'):
            raise ValueError('nonperformance fold in OOF pool')
        pred = path/'oof_predictions.csv'
        if runner.sha256(pred) != info['prediction_sha256']:
            raise ValueError('OOF hash mismatch')
        pieces.append(pd.read_csv(pred))
    joined = pd.concat(pieces, ignore_index=True)
    if joined.row_index.duplicated().any() or set(joined.row_index.to_numpy(int)) != set(population):
        raise ValueError('incomplete or duplicate reference coverage')
    return joined


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--fault-after-first-seed', action='store_true')
    a = p.parse_args()
    if a.repo_root.resolve() != ROOT or not 1 <= a.threads <= 4:
        raise SystemExit('unsafe root or thread count')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or (not a.audit_only and (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else len(__import__('psutil').Process().cpu_affinity())) > a.threads):
        raise SystemExit('unbounded audit resources')
    source = ROOT/'data/raw/mnsol.csv'
    assert runner.sha256(source) == runner.SOURCE_SHA256
    frame = pd.read_csv(source)
    frame['solute'] = frame.SMILES1.map(runner.canonical)
    frame['solvent'] = frame.SMILES2.map(runner.canonical)
    frame['target'] = pd.to_numeric(frame.DeltaGsolv, errors='raise')
    ids = np.arange(len(frame))
    count = sum((BASE/f'seed{seed}_{stage}_fold{fold}/metrics.json').exists()
                for seed in (47,71,97,113,131) for stage in ('train','fit') for fold in range(5))
    if a.audit_only:
        print(json.dumps({'source_sha256': runner.SOURCE_SHA256, 'completed_folds': count,
                          'required_folds': 50, 'output': str(OUT)})); return
    if count != 50 or not AUDIT.is_file():
        raise RuntimeError('all OOF folds and the convergence audit are required')
    audit = json.loads(AUDIT.read_text())
    if audit['folds'] != 50 or audit['unclear']:
        raise RuntimeError('incomplete or unclear convergence audit')
    global NEEDS
    NEEDS = {(int(x['seed']),x['stage'],int(x['fold']))
             for x in audit['extension_required']}
    for seed,stage,fold in NEEDS:
        path=EXT/f'seed{seed}_{stage}_fold{fold}'
        if not (path/'metrics.json').is_file():
            raise RuntimeError(f'extension missing: {path}')
        cfg=json.loads((path/'config.json').read_text())
        chk=torch.load(str(path/'selection_latest.pt'),map_location='cpu',mmap=True,weights_only=False)
        if int(chk['bad_epochs'])<int(cfg['patience']):
            raise RuntimeError(f'extended fold did not early-stop: {path}')
        del chk
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in (47,71,97,113,131):
        result_path = OUT/f'seed{seed}.json'
        pred_path = OUT/f'seed{seed}_predictions.csv'
        if result_path.exists() and pred_path.exists():
            if a.fault_after_first_seed:raise SystemExit(42)
            continue
        labels = runner.group_random_split(frame.solvent.tolist(), seed)
        train, val = ids[labels=='train'], ids[labels=='val']
        fit, test = ids[labels!='test'], ids[labels=='test']
        train_oof = gather(seed, 'train', train)
        fit_oof = gather(seed, 'fit', fit)
        vb = pd.read_csv(VAL_BASE/f'seed{seed}/validation_base.csv')
        if set(vb.row_index.to_numpy(int)) != set(val):
            raise ValueError('validation target rows changed')
        validation_base = np.full(len(frame), np.nan)
        validation_base[vb.row_index.to_numpy(int)] = vb.validation_base.to_numpy(float)
        validation_base[train_oof.row_index.to_numpy(int)] = train_oof.oof_prediction.to_numpy(float)
        decision = runner.choose_analytic(frame, val, train, validation_base)
        original = pd.read_csv(PROJECT/f'runs/baselines/solvgnn/seed{seed}_solvgnn_deterministic_v3/predictions.csv')
        if not np.array_equal(original.row_index.to_numpy(int), test):
            raise ValueError('test target rows changed')
        final_base = np.full(len(frame), np.nan)
        final_base[test] = original.solvgnn.to_numpy(float)
        final_base[fit_oof.row_index.to_numpy(int)] = fit_oof.oof_prediction.to_numpy(float)
        analytic, eligible = runner.analytic_predictions(frame, test, fit, final_base, decision['aggregation'])
        if not np.array_equal(eligible, original.solvgnn_analytic_eligible.to_numpy(bool)):
            raise ValueError('reference coverage changed')
        selected = original.solvgnn.to_numpy(float).copy()
        weight = float(decision['blend'])
        selected[eligible] = (1-weight)*selected[eligible]+weight*analytic[eligible]
        common = original.comparison_eligible.to_numpy(bool)
        if not np.array_equal(common, eligible & original.anchordelta_eligible.to_numpy(bool)):
            raise ValueError('common comparison mask changed')
        y = frame.loc[test, 'target'].to_numpy(float)
        anchor = original.anchordelta.to_numpy(float)
        score = lambda pred: {'rmse': float(np.sqrt(np.mean((pred[common]-y[common])**2))),
                              'mae': float(np.mean(np.abs(pred[common]-y[common])))}
        out = pd.DataFrame({'row_index': test, 'solute': frame.loc[test,'solute'].to_numpy(),
                            'target': y, 'comparison_eligible': common,
                            'anchordelta': anchor, 'solvgnn_base': original.solvgnn.to_numpy(float),
                            'solvgnn_analytical_original': original.solvgnn_analytic.to_numpy(float),
                            'solvgnn_analytical_oof_reselected': selected})
        out.to_csv(pred_path, index=False)
        result = {'seed': seed, 'source_sha256': runner.SOURCE_SHA256,
                  'n_reference_train': len(train_oof), 'n_reference_fit': len(fit_oof),
                  'n_test_common': int(common.sum()), 'oof_validation_decision': decision,
                  'anchor': score(anchor), 'solvgnn_base': score(original.solvgnn.to_numpy(float)),
                  'original_safeguarded': score(original.solvgnn_analytic.to_numpy(float)),
                  'oof_reselected': score(selected), 'prediction_sha256': runner.sha256(pred_path)}
        result_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        if a.fault_after_first_seed: raise SystemExit(42)


if __name__ == '__main__': main()

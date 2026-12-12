"""Inspect all SolvGNN OOF stopping histories before accepting test metrics."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/oof_reference_20261209/solvgnn'
OUT=ROOT/'runs/oof_reference_20261209/solvgnn_convergence'
TASKS=[(seed,stage,fold) for seed in (47,71,97,113,131)
       for stage in ('train','fit') for fold in range(5)]


def audit_one(seed,stage,fold):
    run=BASE/f'seed{seed}_{stage}_fold{fold}'
    cfg=json.loads((run/'config.json').read_text())
    metrics=json.loads((run/'metrics.json').read_text())
    checkpoint=run/'selection_latest.pt'
    current=torch.load(str(checkpoint),map_location='cpu',mmap=True,weights_only=False)
    history=current['history']
    last=int(current['epoch'])
    best=int(current['best_epoch'])
    bad=int(current['bad_epochs'])
    cap=int(cfg['max_epochs'])
    patience=int(cfg['patience'])
    values=np.asarray([float(x['validation_mae']) for x in history],float)
    if len(values)!=last+1 or not np.isfinite(values).all() or best>last:
        raise RuntimeError(f'invalid selection history: {run}')
    if metrics['best_epoch']!=best or metrics.get('smoke'):
        raise RuntimeError(f'metrics/checkpoint mismatch: {run}')
    if last+1>=cap and bad<patience:
        reason='epoch_cap'
    elif bad>=patience:
        reason='early_stopping'
    else:
        reason='unclear'
    previous=values[-50:-25]
    recent=values[-25:]
    record={'seed':seed,'stage':stage,'fold':fold,'n_available':metrics['n_available'],
            'n_reference_held':metrics['n_reference_held'],
            'max_epochs':cap,'patience':patience,
            'last_epoch':last,'best_epoch':best,'bad_epochs':bad,
            'best_validation_mae':float(current['best_mae']),
            'last_validation_mae':float(values[-1]),
            'prior25_min_mae':float(np.min(previous)) if len(previous) else None,
            'last25_min_mae':float(np.min(recent)),
            'stop_reason':reason,
            'needs_extension':bool(reason!='early_stopping'),
            'checkpoint_size_bytes':checkpoint.stat().st_size,
            'checkpoint_mtime_ns':checkpoint.stat().st_mtime_ns}
    return record


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo-root',type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--fault-after-first',action='store_true')
    a=p.parse_args()
    if a.repo_root.resolve()!=ROOT or not 1<=a.threads<=4:
        raise SystemExit('unsafe root or thread count')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or (not a.audit_only and (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else len(__import__('psutil').Process().cpu_affinity()))>a.threads):
        raise SystemExit('unbounded audit resources')
    completed=sum((BASE/f'seed{s}_{t}_fold{f}/metrics.json').is_file() for s,t,f in TASKS)
    if a.audit_only:
        print(json.dumps({'complete':completed,'required':50,'gpu_visible':False,
                          'cpu_affinity':(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else len(__import__('psutil').Process().cpu_affinity())),
                          'output':str(OUT)}));return
    if completed!=50:raise SystemExit('formal OOF folds incomplete')
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for idx,(seed,stage,fold) in enumerate(TASKS):
        target=OUT/f'seed{seed}_{stage}_fold{fold}.json'
        original=BASE/f'seed{seed}_{stage}_fold{fold}/selection_latest.pt'
        if target.exists():
            cached=json.loads(target.read_text())
            if cached['checkpoint_mtime_ns']==original.stat().st_mtime_ns:
                rows.append(cached)
                if a.fault_after_first and idx==0:raise SystemExit(42)
                continue
        record=audit_one(seed,stage,fold)
        target.write_text(json.dumps(record,indent=2))
        rows.append(record)
        print(json.dumps(record),flush=True)
        if a.fault_after_first and idx==0:raise SystemExit(42)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'fold_convergence.csv',index=False)
    summary={'folds':len(rows),'early_stopping':int((table.stop_reason=='early_stopping').sum()),
             'epoch_cap':int((table.stop_reason=='epoch_cap').sum()),
             'unclear':int((table.stop_reason=='unclear').sum()),
             'extension_required':table.loc[table.needs_extension,
                ['seed','stage','fold','best_epoch','last_epoch','stop_reason']].to_dict('records')}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()

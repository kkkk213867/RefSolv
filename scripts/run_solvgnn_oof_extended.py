"""Extend an epoch-capped SolvGNN OOF fold without touching its original run.

Selection and stopping use only records outside the reference fold. The final
model is refitted on the non-held records for the selected number of epochs.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT
sys.path.insert(0,str(ROOT/'scripts'))
import run_solvgnn as runner
from sklearn.model_selection import KFold,GroupShuffleSplit

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--repo-root',type=Path,required=True)
 p.add_argument('--seed',type=int,required=True)
 p.add_argument('--stage',choices=('train','fit'),required=True)
 p.add_argument('--fold',type=int,required=True)
 p.add_argument("--threads",type=int,default=4)
 p.add_argument('--max-epochs',type=int,default=1000)
 p.add_argument('--patience',type=int,default=150)
 p.add_argument('--audit-only',action='store_true')
 p.add_argument('--fault-after-staging',action='store_true')
 a=p.parse_args()
 if a.repo_root.resolve()!=ROOT or a.seed not in runner.SEEDS or a.fold not in range(5): raise SystemExit('unsafe root, seed or fold')
 if not 1<=a.threads<=16 or not 251<=a.max_epochs<=1000 or not 100<=a.patience<=a.max_epochs: raise SystemExit('unsafe resources')
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise SystemExit('CPU-only CUDA boundary required')
 affinity=((len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else len(__import__('psutil').Process().cpu_affinity())))
 if not a.audit_only and affinity>a.threads: raise SystemExit('unbounded CPU affinity')
 source=ROOT/'data/raw/mnsol.csv'
 if runner.sha256(source)!=runner.SOURCE_SHA256: raise SystemExit('MNSol source hash changed')
 config={'seed':a.seed,'stage':a.stage,'fold':a.fold,'threads':a.threads,
         'max_epochs':a.max_epochs,'patience':a.patience,'smoke':False,
         'source_sha256':runner.SOURCE_SHA256,'official_commit':runner.EXPECTED_COMMIT,
         'device':'cpu','fold_excluded_from_epoch_selection':True,
         'extension_from_epoch_cap':True}
 base=ROOT/'runs/oof_reference_20261209/solvgnn'/f"seed{a.seed}_{a.stage}_fold{a.fold}"
 run=ROOT/'runs/oof_reference_20261209/solvgnn_extended'/f"seed{a.seed}_{a.stage}_fold{a.fold}"
 if a.audit_only:
  print(json.dumps({**config,'affinity_count':affinity,'output':str(run),
                    'base_exists':(base/'metrics.json').is_file(),
                    'official_present':(PROJECT/'external/solvgnn/gnn/model/gated_solv_network.py').is_file()}));return
 if not (base/'metrics.json').is_file():raise SystemExit('base fold has not completed')
 base_config=json.loads((base/'config.json').read_text())
 if base_config['max_epochs']!=250 or base_config['patience']!=100:raise SystemExit('unexpected base budget')
 import torch
 previous=torch.load(str(base/'selection_latest.pt'),map_location='cpu',mmap=True,weights_only=False)
 if int(previous['epoch'])!=249 or int(previous['bad_epochs'])>=100:
  raise SystemExit('base fold did not end at epoch cap')
 if not (base/'selection_best.pt').is_file():raise SystemExit('base best checkpoint missing')
 run.mkdir(parents=True,exist_ok=True)
 cp=run/'config.json'
 if cp.exists() and json.loads(cp.read_text())!=config: raise SystemExit('checkpoint config mismatch')
 cp.write_text(json.dumps(config,indent=2))
 for name in ('selection_latest.pt','selection_best.pt'):
  target=run/name
  if not target.exists():
   try:os.link(base/name,target)
   except OSError:shutil.copy2(base/name,target)
 marker=run/'injected_after_staging.txt'
 if a.fault_after_staging and not marker.exists():
  marker.write_text('exit_code=42\n')
  raise SystemExit(42)
 output=run/'oof_predictions.csv'
 if output.exists() and (run/'metrics.json').exists():
  print((run/'metrics.json').read_text());return
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 runner.seed_everything(a.seed*1000+a.fold)
 frame=pd.read_csv(source)
 frame['solute']=frame.SMILES1.map(runner.canonical)
 frame['solvent']=frame.SMILES2.map(runner.canonical)
 frame['target']=pd.to_numeric(frame.DeltaGsolv,errors='raise')
 frame['eps']=pd.to_numeric(frame.eps,errors='raise')
 labels=runner.group_random_split(frame.solvent.tolist(),a.seed)
 ids=np.arange(len(frame));outer_train=ids[labels=='train']
 population=ids[labels=='train'] if a.stage=='train' else ids[labels!='test']
 outer_fold=KFold(n_splits=5,shuffle=True,random_state=a.seed+20261209)
 splits=list(outer_fold.split(population));nonheld,held=splits[a.fold]
 available=population[nonheld];refheld=population[held]
 internal=GroupShuffleSplit(n_splits=1,test_size=.12,random_state=a.seed*101+a.fold)
 inner_train,inner_valid=next(internal.split(available,groups=frame.loc[available,'solvent']))
 tr=available[inner_train];va=available[inner_valid]
 assert not set(refheld)&set(available) and not set(refheld)&set(va)
 species=runner.fixed_species(frame,outer_train)
 api=runner.load_official(PROJECT/'external/solvgnn')
 dset=runner.build_dataset(frame,species,available,api)
 subset=api['Subset'];loader=api['DataLoaderSolvation']
 trainset=subset(dset,tr);validset=subset(dset,va)
 xs,ys=trainset.normalize_features();validset.normalize_features(xs,ys)
 label_scaler=trainset.normalize_labels()
 train_loader=loader(trainset,batch_size=50,shuffle=True)
 valid_loader=loader(validset,batch_size=50,shuffle=False)
 model=runner.make_model(dset,api)
 epoch,history=runner.fit_selection(model,train_loader,valid_loader,label_scaler,
                                    run,a.max_epochs,a.patience,None)
 runner.seed_everything(a.seed*1000+a.fold+1000000)
 final_dataset=runner.build_dataset(frame,species,available,api)
 fitset=subset(final_dataset,available);heldset=subset(final_dataset,refheld)
 sx,sy=fitset.normalize_features();heldset.normalize_features(sx,sy)
 final_scaler=fitset.normalize_labels()
 fitloader=loader(fitset,batch_size=50,shuffle=True)
 heldloader=loader(heldset,batch_size=50,shuffle=False)
 final=runner.make_model(final_dataset,api)
 runner.fit_final(final,fitloader,run,epoch+1)
 got,pred=runner.predict(final,heldloader,final_scaler)
 if not np.array_equal(got,refheld): raise RuntimeError('OOF reference row order changed')
 pd.DataFrame({'row_index':got,'oof_prediction':pred}).to_csv(output,index=False)
 info={**config,'status':'complete','n_available':len(available),'n_reference_held':len(refheld),
       'inner_train_rows':len(tr),'inner_validation_rows':len(va),'best_epoch':epoch,
       'oof_mae':float(np.mean(np.abs(pred-frame.loc[got,'target'].to_numpy(float)))),
       'prediction_sha256':runner.sha256(output)}
 (run/'metrics.json').write_text(json.dumps(info,indent=2))
 print(json.dumps(info))

if __name__=='__main__':main()

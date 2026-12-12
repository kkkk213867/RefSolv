"""Recover original SolvGNN validation-target predictions from archived weights."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
import run_solvgnn as runner


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--fault-after-checkpoint', action='store_true')
    a = p.parse_args()
    if a.repo_root.resolve() != ROOT or a.seed not in runner.SEEDS or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('invalid seed or GPU boundary')
    if not 1 <= a.threads <= 16 or (not a.audit_only and (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else len(__import__('psutil').Process().cpu_affinity())) > a.threads):
        raise SystemExit('CPU affinity exceeds requested threads')
    source = ROOT / 'data/raw/mnsol.csv'
    original = PROJECT / 'runs/baselines/solvgnn' / f'seed{a.seed}_solvgnn_deterministic_v3'
    weights = original / 'selection_best.pt'
    if runner.sha256(source) != runner.SOURCE_SHA256:
        raise SystemExit('source hash mismatch')
    if not a.audit_only and not weights.is_file():
        raise SystemExit('source or archived weights missing')
    run = ROOT / 'runs/oof_reference_20261209/solvgnn_validation_base' / f'seed{a.seed}'
    output = run / 'validation_base.csv'
    info = {'seed': a.seed, 'source_sha256': runner.SOURCE_SHA256,
            'official_commit': runner.EXPECTED_COMMIT, 'gpu_visible': False,
            'cpu_affinity_count': (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else len(__import__('psutil').Process().cpu_affinity())),
            'archived_selection_weights': str(weights), 'output': str(output)}
    if a.audit_only:
        print(json.dumps({**info, 'weights_present': weights.is_file()})); return
    run.mkdir(parents=True, exist_ok=True)
    if output.exists():
        print(json.dumps({**info, 'status': 'checkpoint_resume',
                          'output_sha256': runner.sha256(output)})); return
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    runner.seed_everything(a.seed)
    frame = pd.read_csv(source)
    frame['solute'] = frame.SMILES1.map(runner.canonical)
    frame['solvent'] = frame.SMILES2.map(runner.canonical)
    frame['target'] = pd.to_numeric(frame.DeltaGsolv, errors='raise')
    frame['eps'] = pd.to_numeric(frame.eps, errors='raise')
    labels = runner.group_random_split(frame.solvent.tolist(), a.seed)
    ids = np.arange(len(frame))
    train = ids[labels == 'train']
    val = ids[labels == 'val']
    species = runner.fixed_species(frame, train)
    api = runner.load_official(PROJECT / 'external/solvgnn')
    dataset = runner.build_dataset(frame, species, np.concatenate([train, val]), api)
    subset, loader = api['Subset'], api['DataLoaderSolvation']
    trainset, valset = subset(dataset, train), subset(dataset, val)
    xs, ys = trainset.normalize_features()
    valset.normalize_features(xs, ys)
    scaler = trainset.normalize_labels()
    model = runner.make_model(dataset, api)
    checkpoint = torch.load(weights, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    observed, prediction = runner.predict(model, loader(valset, batch_size=50, shuffle=False), scaler)
    if not np.array_equal(observed, val):
        raise RuntimeError('validation row order changed')
    result = pd.DataFrame({'row_index': observed,
                           'solute': frame.loc[observed, 'solute'].to_numpy(),
                           'target': frame.loc[observed, 'target'].to_numpy(float),
                           'validation_base': prediction})
    result.to_csv(output, index=False)
    (run / 'manifest.json').write_text(json.dumps({**info, 'status': 'complete',
          'n_validation': len(val), 'output_sha256': runner.sha256(output)}, indent=2))
    print(json.dumps({**info, 'status': 'complete', 'n_validation': len(val),
                      'output_sha256': runner.sha256(output)}), flush=True)
    if a.fault_after_checkpoint:
        raise SystemExit(42)


if __name__ == '__main__':
    main()

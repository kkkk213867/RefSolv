# Optional modern comparators

These entrypoints reconstruct supplementary comparators. Their eligible rows
match the supplementary reference-budget recipe. Run
`run_benchmark.py --suite supplementary` first, as detailed in the reproduction
guide. Keep the resulting tables separate from the primary 85-feature matched
comparison. Weight files and representations are generated locally and ignored
by Git.

## Chemprop and CheMeleon

Use a separate Python 3.11 environment with `requirements-optional.txt`.
Chemprop 2.2.1 is discovered on PATH, or through `REFSOLV_CHEMPROP`. The original
recipe trains two-component D-MPNN from scratch or a CheMeleon-pretrained
disconnected-mixture D-MPNN. It uses 16 epochs with validation selection. The
CheMeleon weight source is the [official fixed deposit](https://zenodo.org/records/15460715).

```bash
python scripts/fetch_optional_models.py --model chemeleon
for seed in 47 71 97 113 131; do
  python scripts/safe_run.py --threads 8 --timeout 3600 -- run_chemprop.py --seed "$seed" --run-tag "chemprop_seed${seed}" --foundation scratch --epochs 16
  python scripts/safe_run.py --threads 8 --timeout 3600 -- run_chemprop.py --seed "$seed" --run-tag "chemeleon_seed${seed}" --foundation chemeleon --epochs 16
done
```

The shell loop is a serial Linux example. Each invocation also works separately.
CheMeleon uses MD5 `6a80b54fdb7de37ef0374d302f01e8ce`; the helper checks the
downloaded weights before the training entrypoint uses them.

## Uni-Mol2 frozen representation

The recorded extraction runtime used Python 3.10.18, PyTorch 2.4.1, NumPy 2.2.6,
pandas 2.3.3, scikit-learn 1.7.2, RDKit 2026.03.5, and unimol-tools 0.1.6.
Use `requirements-unimol2.txt` in a separate environment. The
[official tools](https://github.com/deepmodeling/unimol_tools) load the 84M model
from [the official model source](https://huggingface.co/dptech/Uni-Mol2).

```bash
python scripts/fetch_optional_models.py --model unimol2 --audit-only
python scripts/fetch_optional_models.py --model unimol2
```

The fixed weight SHA-256 is
`5b9241630f1cf0b173fb06d1e76096e5daf5f91c3e51b066ba69524dafe60e35`.
The downloader places it in `assets/unimol2/modelzoo/84M/checkpoint.pt`.
The extractor directs the tool's weight lookup to that same directory.

Select one GPU index and its matching UUID from your own resource audit. Use an
external timeout and verify a single interrupted/resumed extraction before any
batch execution:

```bash
timeout 1800 python scripts/extract_unimol2.py --repo-root . --run-tag unimol2_features --gpu DEVICE_INDEX --gpu-uuid DEVICE_UUID --fault-after-chunks 1
# After the intentional exit 42, repeat without --fault-after-chunks.
```

The extractor rejects a mismatched or occupied GPU and limits its memory
fraction. Representation extraction never loads target-value columns. For the
prediction heads, return to the main CPU environment:

```bash
python scripts/safe_run.py --threads 8 --timeout 3600 -- run_unimol2_head.py --embedding-run-tag unimol2_features --run-tag unimol2_heads
```

## ChemFM frozen representation

Use the Python 3.11 optional environment and
[ChemFM/ChemFM-1B](https://huggingface.co/ChemFM/ChemFM-1B), revision
`f99dc2e89726539bb9cf31b2e2b4360650bac6a8`. This model is a large optional
download; it is not required for the primary MNSol, SolvGNN, or external-domain
comparisons. The downloader prefers `hf-mirror.com` unless `HF_ENDPOINT` is
explicitly set, and verifies the complete weight SHA-256.

```bash
python scripts/fetch_optional_models.py --model chemfm --audit-only
python scripts/fetch_optional_models.py --model chemfm
```

For extraction, supply `REFSOLV_GPU_INDEX`, `REFSOLV_GPU_UUID`, and matching
`CUDA_VISIBLE_DEVICES` for the single device you have audited. Set
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and all three numerical-library thread
variables (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`) to `2`.
Use a process-local HOME/cache inside this checkout. Then:

```bash
timeout 1800 python scripts/extract_chemfm.py --repo-root . --run-tag chemfm_features --fault-after-batches 1
# After the intentional exit 42, repeat without --fault-after-batches.
python scripts/safe_run.py --threads 8 --timeout 3600 -- run_chemfm_head.py --embedding-run-tag chemfm_features --run-tag chemfm_heads
```

The extractor uses last-nonpadding and masked-mean token representations, with
fixed PCA/head candidates selected on training/validation solvents. The model is
frozen during extraction. GPU cache and partial extraction arrays remain within
the run directory. These optional GPU paths were not rerun as part of the public
release validation; the preserved experiment evidence is distinguished from the
CPU release checks in `VALIDATION.md`.


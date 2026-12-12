# Reproduction guide

Commands are run from the checkout root. Use the registered datasets and
environments; do not substitute a differently processed MNSol table. Main CPU
settings were verified in Python 3.11.15 with NumPy 1.26.4, pandas 2.2.3,
scikit-learn 1.5.2, CatBoost 1.2.10, and RDKit 2024.09.6. Dependency files contain
portable package requirements, with no environment prefixes or machine paths.

For a China-based package index, add
`-i https://pypi.tuna.tsinghua.edu.cn/simple` to pip installation. Reuse a matching
environment when available. Data URLs remain their official versioned sources.

## 1. Verify preserved evidence

This requires no training and no dataset access:

```bash
python -m pytest tests -q
python scripts/verify_results.py
python scripts/verify_oof_results.py
python scripts/rebuild_tables.py
```

The first command verifies split/reference isolation, stored selection decisions,
measurement-free prediction archives, device rejection, timeout, and resume. The
second checks the original matched-information records and empirical error-budget
identity. The third checks the paper's out-of-fold (OOF) analytical records,
prediction-only archives, row alignment and aggregation. A release checksum
manifest covers the committed files. `rebuild_tables.py` writes regenerated
tables into `runs/rebuilt_tables/` and marks the original analytical table as
historical.

After obtaining the source data under their terms:

```bash
python scripts/fetch_data.py --dataset all --accept-source-terms
python scripts/verify_results.py --with-labels
python scripts/verify_oof_results.py --with-labels
python scripts/verify_external_results.py
python scripts/rebuild_tables.py --with-external-labels
python scripts/analyze_error_budget.py
python scripts/endpoint_counts.py
python scripts/analyze_mnsol_endpoints.py
python scripts/safe_run.py --threads 4 --timeout 600 -- analyze_external_domains.py --run-tag archived_external_analysis --bootstrap-samples 10000
```

These commands reconstruct labels locally and score frozen predictions. The OOF
verifier independently recomputes five tree and five SolvGNN split scores for
every archived method on the same reference-assisted rows. The external
analysis uses archived dGsolvDB1 predictions, predefined descriptor
strata, and solute-cluster bootstrap. `analyze_error_budget.py` reconstructs all
four cohort rows of the error decomposition directly from predictions and source
labels. It checks the reconstructed values against the archived table.

## 2. Train the matched MNSol comparison

```bash
python scripts/run_benchmark.py --suite mnsol --dry-run
python scripts/run_benchmark.py --suite mnsol --threads 8
```

This runs five solvent-group splits with four matched estimators, a
validation-selected structural base, and validation-selected aggregation/blend
weights. The outputs are under `runs/same_information_controls/mnsol/`.

An explicit fault/resume check for one actual training task is:

```bash
python scripts/safe_run.py --threads 8 --timeout 900 -- run_mnsol.py --seed 47 --run-tag training_control_check --fault-after-validation
# The intentional first exit code is 42. Rerun without the fault flag:
python scripts/safe_run.py --threads 8 --timeout 900 -- run_mnsol.py --seed 47 --run-tag training_control_check
```

The second call reuses the frozen validation decisions and finishes the final
fit. Completed predictions are reused after their hash is verified. A changed
configuration is rejected. For an interrupted fit before validation is complete,
that unfinished fitting stage is rerun; tree estimators are not checkpointed
mid-tree. SolvGNN has epoch-level checkpoints.

The manuscript's principal tree-model analytical comparator has a separate
five-fold OOF reference fit and validation re-selection. After the matched
MNSol suite, audit one bounded task and test its stop/resume behavior:

```bash
python scripts/safe_run.py --threads 4 --timeout 60 --audit-only -- run_mnsol_oof.py --seed 47 --run-tag seed47_reproduced
python scripts/safe_run.py --threads 4 --timeout 1200 -- run_mnsol_oof.py --seed 47 --run-tag seed47_reproduced --fault-after-first-fold
# The injected exit code is 42; the next call reuses the completed fold.
python scripts/safe_run.py --threads 4 --timeout 1200 -- run_mnsol_oof.py --seed 47 --run-tag seed47_reproduced
```

`runs/oof_analytical/mnsol_tree/seed47_reproduced/metrics.json` records the fold
choices, validation decision, and assisted-query scores. Repeat with the four
remaining registered seeds only after the single task completes. The released
OOF prediction archive is verified independently by `verify_oof_results.py`.

## Absolute-endpoint consistency check

The index-only endpoint registry and stored reference pairs are checked by the
pytest suite without raw data. After fetching the registered MNSol source,
`endpoint_counts.py` reconstructs the four pair types and coverage for all five
splits. `analyze_mnsol_endpoints.py` reconstructs both the original and strict
absolute-only errors and the 10,000-draw paired solute-cluster intervals from
prediction-only archives, checking them against the recorded tables. Outputs go
under `runs/rebuilt_endpoint_results/`.

To refit the strict absolute-only route on a Linux host, run five bounded tasks:

```bash
for seed in 47 71 97 113 131; do
  python scripts/safe_run.py --threads 8 --timeout 900 -- run_mnsol_endpoint.py \
    --seed "$seed" --run-tag "endpoint_abs_seed${seed}_reproduced"
done
```

Reduce `--threads` on smaller machines. The original output records and
measurement-free predictions are in `results/records/endpoint_matched_mnsol/`
and `results/predictions/endpoint_matched_mnsol/`. Frozen endpoint counts, metrics,
and bootstrap summaries are in `results/tables/endpoint_matched_mnsol/`.

## 3. Train SolvGNN and the matched correction

The primary MNSol suite must exist first because SolvGNN joins its predictions on
the same eligible query rows. Set up a separate Python 3.10 environment. The
verified legacy runtime used Python 3.10.16, PyTorch 2.2.1, DGL 1.1.3, NumPy
1.26.4, pandas 2.2.3, scikit-learn 1.6.1, and RDKit 2024.09.6.

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-solvgnn.txt
python scripts/fetch_solvgnn.py
python scripts/safe_run.py --threads 4 --timeout 300 -- solvgnn_compatibility.py --run-tag solvgnn_runtime_check
python scripts/run_benchmark.py --suite solvgnn --threads 8
python scripts/safe_run.py --threads 8 --timeout 600 -- check_solvgnn_convergence.py --run-template 'seed{seed}_solvgnn_deterministic_v3' --output-prefix solvgnn_reproduced
```

`fetch_solvgnn.py` retrieves pinned source files and the released training settings
only. It skips the published pretrained checkpoint. Every upstream file is
checked against its Git blob ID. Training and scoring are CPU-only. Checkpoints
and graphs stay below this checkout. Selection/final-fit losses and best epochs
are recorded. Large generated checkpoints are not committed.

The principal SolvGNN analytical comparator uses fold-excluded reference
predictions. The existing SolvGNN suite above supplies the outer-model weights
and target predictions. Recover each validation-target prediction with
`run_solvgnn_validation_base.py`, then run
`run_solvgnn_oof_fold.py --seed SEED --stage train|fit --fold 0..4` through
`safe_run.py`. Each fold excludes the held reference from model fitting and
epoch selection. Its selection and final-fit checkpoints resume after a timeout.
Begin with one `--smoke` fold, inject `--fault-after-epoch-zero`, resume it,
and inspect its resources before running the 50 formal folds. Formal folds use
250 epochs and patience 100. `audit_solvgnn_convergence.py` identifies folds
that reached the cap. Extend only those folds with
`run_solvgnn_oof_extended.py` (1000 epochs, patience 150), then call
`aggregate_solvgnn_converged.py`. This aggregation requires every original
fold and every flagged extension to pass its convergence and checksum checks.
Use a finite timeout for every call and run folds serially unless a fresh
resource audit supports parallel execution. The frozen output of the original
50-fold run, including the 17 extended-fold records, is released under
`results/tables/oof_analytical/` and can be re-scored without retraining.

## 4. Train the external comparisons

```bash
python scripts/run_benchmark.py --suite solvatum --threads 8
python scripts/run_benchmark.py --suite dgsolvdb1 --threads 8
python scripts/run_benchmark.py --suite compsol --threads 8
```

Solv@TUM preparation reconstructs non-target reference measurements and fixed
external structures. Target-specific fitting freezes predictions before the
label-joining entrypoint runs. The matched-information controls reuse those
features and references. Its three fixed aggregation choices are preserved.

dGsolvDB1 fitting uses MNSol and frozen hyperparameters. External labels are joined
only for query-specific declared reference values and final scoring, according
to [the external protocol](PROTOCOLS.md). Five seed outputs are combined for the
source/distance analysis. CompSol first reconstructs its source cache, then
evaluates correction and strong structural prediction on the same rows.

The larger Solv@TUM structural-comparator table is regenerated after the Solv@TUM
suite with:

```bash
python scripts/safe_run.py --threads 8 --timeout 3600 -- solvatum_baselines.py --run-tag solvatum_same_protocol_baselines_v1 --trees 150
python scripts/safe_run.py --threads 4 --timeout 600 -- score_solvatum_baselines.py --run-tag solvatum_same_protocol_baselines_v1
```

## 5. Supplementary model/measurement controls

```bash
python scripts/run_benchmark.py --suite supplementary --threads 8
```

This reconstructs the earlier descriptor/CatBoost reference recipe and the
reference-value, residual, Ridge-difference, ExtraTrees-difference, and
CatBoost-difference controls across reference budgets. The optional neural and
frozen-representation comparators use these matching query rows; see
[their setup](OPTIONAL_MODELS.md).

## Resource control and stopping

`safe_run.py` executes one entrypoint, constrains affinity and numerical-library
threads, hides GPUs, and gives the process group a finite deadline. Ctrl+C and
timeout terminate its child processes. On large shared hosts it reserves at
least 30 visible CPUs. On smaller workstations it leaves at least one CPU; reduce
`--threads` to the limit reported by the audit. Run suites serially unless an
independent resource audit supports a different schedule.

The operational software fixture used by the tests is explicitly synthetic and
is never interpreted as chemical evidence. GPU extraction requires a separately
chosen index and UUID, an empty compute-process list, sufficient memory, and a
single-task fault/resume check before any parallel use.


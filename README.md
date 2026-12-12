# RefSolv

**Reference-conditioned solvation free-energy prediction for unseen solvents.**

RefSolv studies how an existing experimental measurement of a solute in a reference
solvent can improve prediction in a target solvent. It compares direct conditional
regression, learned free-energy differences (AnchorDelta), a paired-difference
adaptation, and analytical correction using the same available measurements.

The repository contains portable experiment code, fixed solvent-group splits,
reference indices, selected configurations, prediction-only archives, convergence
records, and machine-readable result tables. Raw experimental datasets and large
pretrained models are obtained separately from their registered sources.

## Quick start

Use Python 3.11 for the CPU experiments. Install dependencies in a new environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q
python scripts/verify_results.py
python scripts/verify_oof_results.py
```

On Windows, activate with `.venv\Scripts\activate`. The main training supervisor
supports Linux CPU affinity and Windows process affinity. SolvGNN uses a separate
Python 3.10 environment described in [the reproduction guide](docs/REPRODUCING.md).

Read [the dataset terms and provenance](docs/DATA.md) before fetching sources:

```bash
python scripts/fetch_data.py --dataset all --audit-only
python scripts/fetch_data.py --dataset all --accept-source-terms
python scripts/verify_results.py --with-labels
python scripts/verify_oof_results.py --with-labels
python scripts/verify_external_results.py
python scripts/rebuild_tables.py --with-external-labels
python scripts/analyze_error_budget.py
```

The source downloader checks SHA-256 hashes. It retrieves only the required
workbook from the large SolProp archive through HTTP ranges. Previously verified
files are reused. Source files, generated features, caches, weights, and new runs
are kept in ignored directories inside this checkout.

## Retraining

Inspect the commands before running a suite:

```bash
python scripts/run_benchmark.py --suite mnsol --dry-run
python scripts/safe_run.py --threads 8 --timeout 600 --audit-only -- run_mnsol.py --seed 47 --run-tag mnsol_seed47_sameinfo_v1
python scripts/run_benchmark.py --suite mnsol --threads 8
```

Other suites are `solvatum`, `dgsolvdb1`, `compsol`, `solvgnn`, and
`supplementary`. They run serially with stage checkpoints and a timeout per task.
The supervisor hides GPUs and leaves at least 30 visible CPUs on hosts with more
than 30 CPUs. Optional representation extraction requires an explicitly selected
GPU and an identity/occupancy check; see [optional comparators](docs/OPTIONAL_MODELS.md).

## Selected recorded results

RMSE is in kcal/mol. MNSol values are means over five predefined solvent-group
splits. External values below score ensemble predictions on assisted queries.

| Dataset and scope | Direct conditional | AnchorDelta | Paired difference | Analytical correction |
| :--- | :---: | :---: | :---: | :---: |
| MNSol, matched-information comparison | 0.5402 | 0.3616 | 0.3685 | **0.5910 (OOF)** |
| MNSol, absolute-only refit | 0.4222 | 0.3438 | 0.3476 | 0.4570 (original protocol) |
| Solv@TUM, any available reference | 1.1170 | 0.5906 | 0.5347 | 0.7897 |
| dGsolvDB1, declared references | — | 1.7336 | — | 1.3594 |

The original MNSol protocol has no cross-endpoint query/reference pairs because
its absolute and relative solutes are disjoint. The absolute-only refit removes
relative records from fitting and validation as well. AnchorDelta's mean RMSE
improvement over Direct is 33.1% under the original protocol and 18.6% in the
absolute-only refit; paired solute-cluster 95% intervals are 27.1–39.1% and
10.4–25.6%, respectively. The strict refit favors AnchorDelta in four of five
solvent partitions.

The principal MNSol analytical correction uses nested five-fold out-of-fold
(OOF) reference predictions. Each held reference is excluded from fitting and
fold-specific model-family selection. Outer validation queries select aggregation
and blending. Its five-split mean RMSE is **0.5910** on the same assisted rows as
the other MNSol methods. The earlier **0.5814** correction used training-set-internal
reference predictions and is retained only as a historical diagnostic. The
principal SolvGNN comparison also uses OOF references: uncorrected and
OOF-corrected mean RMSEs are 0.5391 and 0.5612. The older 0.5098 safeguarded
SolvGNN correction is a historical in-sample diagnostic. See the
[OOF evidence tables](results/tables/oof_analytical/README.md) and
[protocol definitions](docs/PROTOCOLS.md).

The exact unrounded values, full-test fallback scores, standard deviations,
per-split results, and external strata are under `results/`. Read the
[protocol definitions](docs/PROTOCOLS.md) before comparing rows: reference
availability and the role of each dataset differ. The five MNSol splits can share
records and are not five independent datasets. The paired-difference comparator
is adapted to free-energy regression; it does not reproduce Solvmate's original
solubility-ranking experiment.

## Contents

| Directory | Contents |
| :--- | :--- |
| `scripts/` | Training, acquisition, scoring, analysis, and resource-control entrypoints |
| `configs/` | Fixed source hashes, upstream source versions, experiment settings |
| `splits/` | Five exact MNSol split assignments and index-only reference pairs |
| `results/tables/` | Aggregate, per-split, convergence, and cross-source tables |
| `results/records/` | Frozen selection decisions and evaluation records |
| `results/predictions/` | Compressed model outputs without experimental labels |
| `docs/` | Reproduction instructions, dataset terms, protocol definitions, validation |
| `tests/` | Reference isolation, evidence consistency, timeout/resume, and device checks |

Original code is released under the [MIT license](LICENSE). Original datasets,
upstream implementations, and pretrained weights retain their own terms; see
[third-party sources](THIRD_PARTY.md).


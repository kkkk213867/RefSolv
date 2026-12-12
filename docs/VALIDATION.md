# Release validation

The release was assembled from the experiment sources and the recorded outputs,
with source SHA-256 hashes retained in `source_provenance.json`. Original model
definitions and prediction formulas were preserved. File locations and run
identifiers were made portable, and resource checks were generalized to an
explicitly selected device.

Completed checks:

| Check | Observed outcome |
| :--- | :--- |
| Source acquisition | All four raw-source SHA-256 values matched the registered experiment inputs. The CombiSolv workbook was fetched by ZIP-member ranges. |
| SolvGNN acquisition | Fixed upstream source and released settings were downloaded and every Git blob verified; pretrained checkpoints were excluded. |
| Preserved MNSol results | Twenty original estimator choices and forty prediction/metric endpoints across five splits were independently recalculated. The original analytical row is an in-sample historical diagnostic. |
| Principal MNSol tree OOF | Five nested cross-fit records and prediction-only archives were checked for test-row identity, reference eligibility, fold-specific model choices, hashes and mean RMSE 0.590991. With source labels, all ten method-by-split RMSE/MAE pairs were recomputed. |
| Principal SolvGNN OOF | Five corrected prediction archives and 17 extended-fold convergence rows were checked. With source labels, all fifteen method-by-split RMSE/MAE pairs were recomputed; the analytical mean RMSE is 0.561245. |
| Preserved Solv@TUM results | Thirty-two ensemble scoring endpoints were recalculated from source labels and prediction-only archives. |
| Preserved dGsolvDB1 results | The 1,682 assisted rows reproduced ensemble RMSE 4.0875160 (structure), 1.7335949 (learned correction), and 1.3594358 (analytical correction). |
| Bootstrap identities | Original opaque solute-cluster indices preserve the sampling order across canonicalization versions. |
| Error decomposition | All four cohort rows were reconstructed from source labels and predictions. |
| Real training fault/resume | A fresh seed-47 MNSol task ran in an isolated checkout using eight CPU threads and no GPU. It deliberately exited 42 after validation, resumed to completion, and preserved its validation checkpoint byte-for-byte. |
| Real training agreement | Maximum RMSE difference from the original four-estimator seed-47 record was 2.22e-16; CSV byte equality was not asserted. |
| Operational safety | Tests exercised timeout termination, checkpoint resume, device-identity rejection, output-path confinement, and reference-pool isolation. |
| Unicode filesystem access | SDF loading was tested through a binary stream so filesystem encoding does not change the dataset content. |
| MNSol endpoint consistency | The processed source has 337 absolute and 90 relative solutes with no overlap. All five split reference lists have zero absolute--relative and relative--absolute pairs. |
| Absolute-only refit | All four matched routes were retrained on absolute-only fitting/validation records in the original five solvent splits. Direct/AnchorDelta mean assisted RMSE was 0.4222/0.3438 kcal/mol on 866 split-query records. |
| Paired cluster interval | Ten thousand solute-cluster draws gave 27.05--39.10% for the original 33.06% gain and 10.41--25.65% for the strict absolute-only 18.58% gain. |
| Endpoint task controls | The new training entrypoint passed CPU/device audit, exited 42 after an injected validation-stage fault, resumed with the same validation checkpoint, and exited 124 under a one-second deadline. |
| Principal tree OOF task controls | A seed-47 task used four CPUs and no GPU, deliberately exited 42 after its first reference fold, timed out with exit 124, then resumed to RMSE 0.676454867473407, matching the released seed-47 record. |
| SolvGNN OOF code audit | The portable fold, extension, validation-recovery, convergence, and aggregation entrypoints passed syntax and path/resource audit. Their full retraining was not repeated during this release update. |

The release validation retrained one matched MNSol split. It did not rerun the
entire benchmark matrix, the 50 SolvGNN OOF folds, or optional GPU
representation extraction. Frozen OOF records and label-free predictions are
kept separate from release-time retraining. The principal analytical
comparisons can be independently re-scored from the registered MNSol source
using `scripts/verify_oof_results.py --with-labels`.

For the main model's one-split resource check, no external environment or original
experiment file was modified. A timeout terminates the task's process group.
Previously completed stages can be resumed; unfinished tree-model fitting stages
restart from their fixed seeds.


# Principal out-of-fold analytical comparisons

These tables contain the current paper's MNSol analytical correction results.
All means and sample standard deviations weight the five confirmed solvent
partitions equally. Per-split rows use the same reference-assisted test queries
as their listed AnchorDelta comparator.

| Table | Scope |
| :--- | :--- |
| `mnsol_tree_per_split.csv`, `mnsol_tree_summary.csv` | Nested five-fold tree reference predictions, including fold-internal model-family selection; mean analytical RMSE 0.590991. |
| `solvgnn_per_split.csv`, `solvgnn_summary.csv` | Fifty fold-excluded SolvGNN reference fits with validation-selected aggregation and blend; mean analytical RMSE 0.561245. |
| `solvgnn_extended_convergence.csv` | The 17 folds extended after reaching 250 epochs; all stopped by validation patience. |

The prediction archives omit labels and molecular identities. Their checksums,
validation decisions and per-split metrics are in `../../records/oof_analytical/`.
`scripts/verify_oof_results.py` checks table aggregation, row alignment,
reference eligibility, archived model outputs and hashes. With `--with-labels`,
it also recomputes RMSE and MAE against the separately obtained MNSol source.

Historical in-sample correction scores remain in the original matched-comparison
and SolvGNN V3 tables, clearly marked as legacy diagnostics. They are not used
for the manuscript's 0.5910 or 0.5612 principal analytical comparisons.

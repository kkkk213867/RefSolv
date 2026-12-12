# Recorded evidence

`tables/` contains aggregate scientific results and per-split/source/distance
tables. `records/` contains matched-estimator configurations, frozen validation
choices, and evaluation metrics. `predictions/` contains deterministic-gzip CSVs
of model outputs with row identifiers and eligibility flags.

The manuscript's principal MNSol and SolvGNN analytical comparisons are under
`tables/oof_analytical/`, `records/oof_analytical/`, and
`predictions/oof_analytical/`. Their reference predictions are out of fold.
Older `matched_comparisons/mnsol_*` and `solvgnn_deterministic_v3_*` tables
retain in-sample analytical diagnostics, marked by the
`reference_prediction_protocol` field. These older analytical rows are not the
principal paper comparators. Run `python scripts/verify_oof_results.py` to check
the current archives, or add `--with-labels` after obtaining the source data.

Experimental labels, reference values, molecular structures, free-text record
names, private filesystem paths, and training checkpoints are not included in
the prediction archives. Obtain source data using `scripts/fetch_data.py` and
reconstruct the labels for scoring as documented in the reproduction guide.

Hashes inside historic evaluation records refer to the original experiment files
before measurement-column removal. `SHA256SUMS.json` at repository root covers
the actual public release files. These two hash scopes are distinct. The source
code provenance file similarly records the original experiment source hashes,
while the release manifest covers portable public source bytes.

Reference eligibility and label access are described per dataset in
`docs/PROTOCOLS.md`. In particular, dGsolvDB1's query-specific declared references
are not MNSol training-only references. The supplementary CatBoost/descriptor
recipe and the primary matched-information ExtraTrees recipe remain separate.


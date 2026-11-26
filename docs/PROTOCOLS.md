# Experiment definitions

All energy errors are reported in kcal/mol. An assisted query has at least one
available measurement of the same solute in a permissible reference solvent.
RMSE measures the typical error with greater weight on large deviations; MAE
measures average absolute error. Full-test results retain a structural-model
prediction when no reference is available.

## Matched-information MNSol comparison

The processed source has 2,486 records, 427 solutes, and 100 solvents, including
2,369 absolute and 117 relative records. Seeds `47,71,97,113,131` define five
preconfirmed solvent-group splits. Sorted unique solvent identifiers are shuffled
with NumPy's generator and assigned 80/10/10 groups to training/validation/test.
The row assignments and reference pairs are under `splits/`.

Training pairs use other training rows of the same solute. Validation queries use
training references. After selection is frozen, the final fit uses training plus
validation and test references come exclusively from that combined pool. A test
solvent never enters fitting, selection, or the reference pool. Self-pairs are
removed. Each query contributes total pair weight one.

The matched pair vector has 85 dimensions: 38 solute surface features, 8 target
solvent physical descriptors, 8 reference descriptors, their 8 differences,
10 RDKit descriptors for each solvent, the measured reference value, and two
relative-record flags. All matched tree models use 300 ExtraTrees, feature
fraction 0.7, and minimum leaf size 1.

| Estimator | Fitted response | Reconstruction |
| :--- | :--- | :--- |
| Direct conditional regression | Absolute target value; reference value included in input | Direct model output |
| AnchorDelta | Target minus reference; reference value included in input | Reference plus learned difference |
| Paired-difference adaptation | Target minus reference; reference-value input removed | Reference plus learned difference |
| Analytical correction | Frozen structural predictor | Target structural prediction plus measured-minus-predicted reference residual |

Mean/median aggregation and blend weights `{0,0.25,0.5,0.75,1}` are selected by
validation RMSE independently for each estimator. The structural candidate set is
Ridge, random forest, ExtraTrees, histogram gradient boosting, CatBoost, and two
fixed equal-weight ensembles. Exact settings and frozen choices are in code and
`results/records/`. Five-split means use equal split weights; standard deviations
are sample standard deviations. Shared observations across splits remain shared.

## SolvGNN

The upstream source commit and each source-file Git blob are pinned. Training
uses the same MNSol splits and eligible query/reference rows. The released
architecture has 99,341,169 trainable parameters. Molecular graphs retain the
released dielectric, volume, and refractivity features; per-call RDKit conformer
seeds make feature construction repeatable. Adam uses learning rate 1e-4,
batch size 50, and zero weight decay. Validation MAE drives a plateau scheduler
(factor 0.4, patience 50) and early stopping (patience 150). Targets are
standardized using each fitting stage. Test targets are masked during graph
training. A fresh train-plus-validation fit runs for best zero-based epoch + 1.

The three relevant outputs are SolvGNN alone, full analytical reference
correction, and a validation-selected safeguarded correction. Only deterministic
V3 records are retained in the primary SolvGNN comparison. Graph compatibility
shims are process-local; upstream files remain unchanged.

## External datasets

| Dataset | Cohort and measurement availability | Fitting and evaluation |
| :--- | :--- | :--- |
| Solv@TUM | 455 fixed target queries in carbon tetrachloride, chloroform, and hexadecane; 273 have any reference and 173 have at least three distinct reference solvents | Fit target-specific models on CombiSolv-Exp with external-solute separation. Non-target solvent measurements provide references. The archived prediction stage freezes outputs before the scoring join. This is a fixed external evaluation following method development, not a newly recruited prospective blind study. |
| dGsolvDB1 | 1,682 assisted records after source and exact-pair exclusions; 318 solutes and 30 target solvents | Fit on MNSol. Exclude CompSol/FreeSolv/Minnesota sources and exact canonical MNSol pairs. References are query-specific declared measurements; other queried records can supply references. The setting differs from MNSol's training-reference-only evaluation. |
| CompSol | 3,548 processed records selected from CombiSolv-Exp; seeds `71,97,113,131,149` | Solvent-group evaluation and validation-only reference choices; compare with a validation-selected strong structural base. |

Solv@TUM uses seeds `11,22,33,44,55`, 300-tree matched models, and fixed reference
aggregation (median for carbon tetrachloride, mean for the other targets).
dGsolvDB1 uses those five seeds, 500 ExtraTrees, a learned blend weight of 0.75,
and unblended mean analytical correction. Per-source and descriptor-distance
analyses compare the same query rows. Confidence intervals resample solute
clusters 10,000 times. No external test-label-fitted selector is used.

`splits/dgsolvdb1_clusters.csv` fixes opaque solute-cluster identifiers in the
original canonical-name order. This keeps bootstrap draws stable when a later
RDKit release changes a molecule's canonical SMILES spelling. The index file
contains neither experimental values nor molecular structures.

## Supplementary recipes and numerical reproducibility

The earlier CatBoost/descriptor and frozen-representation comparisons use their
own recorded recipe and matching reference eligibility. Their MNSol figure of
approximately 0.3753 is separate from the matched-information ExtraTrees result
of 0.3616. Keep these tables separate when making comparisons.

The public sources preserve model mathematics, random states, sample order,
validation decisions, and data hashes. Portability changes replace machine paths,
discover tools, read SDF files through binary streams, validate output names, and
replace a machine-specific GPU identity with explicit user selection. Source
provenance hashes are in `docs/source_provenance.json`.

CSV serialization and parallel floating-point summation can change byte hashes
without changing errors. Frozen external predictions accept either the original
hash or exact query identities plus matching numeric predictions within 1e-7,
with the regenerated freeze record's own hash verified. Larger deviations fail
and require investigation; the code does not silently accept a different result.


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

The [official MNSol manual](https://comp.chem.umn.edu/mnsol/mnsol_Manual_v2.0.1-2020.5.20.pdf)
defines absolute endpoints as gas-to-liquid solvation and relative endpoints as
water-to-organic transfer. The processed source has 337 absolute and 90 relative
solute identities with no overlap. The original same-solute pair rule therefore
creates zero cross-endpoint pairs. The index-only cluster/endpoint registry in
`splits/mnsol_endpoint_registry.csv` allows this property to be checked without
redistributing molecular structures or measurements.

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

The paper's principal analytical comparator replaces training-set-internal
reference predictions with nested five-fold out-of-fold (OOF) predictions. A
held reference is omitted from both its fold's model fitting and its internal
solvent-group model-family selection. The outer validation set selects mean or
median residual aggregation and a blend weight. The procedure is repeated for
the final training-plus-validation reference pool while the original outer
target predictions and test queries stay fixed. Its mean assisted RMSE is
0.590991. The `analytic_transport` row in the older matched-comparison tables
uses in-sample reference predictions (mean RMSE 0.581447) and is a historical
diagnostic. The principal OOF records, label-free predictions and tables are
under `results/{records,predictions,tables}/oof_analytical/`.

### Absolute-only refit and cluster interval

`run_mnsol_endpoint.py` retains the original five solvent splits and four method
routes, then restricts training, validation, final fitting, test queries, and
reference pools to absolute records. The structure model is selected again using
absolute-only validation. The four conditional routes use the original tree
settings, random-state offsets, sample weights, and ten aggregation/blend choices.
On 866 assisted absolute split-query records, Direct and AnchorDelta mean RMSE are
0.4222 and 0.3438 kcal/mol. They differ from the original mixed-fit scores even
though both protocols have zero cross-endpoint pairs.

For the paired interval, the sampling unit is a solute identity. Each of 10,000
draws samples complete solute clusters with replacement and retains every query
appearance of the selected solute across the five fixed partitions. The same draw
is applied to Direct and AnchorDelta. RMSE is computed within each partition;
the two five-partition mean RMSEs then give `100*(1-RMSE_delta/RMSE_direct)`.
The original and absolute-only 95% percentile intervals are 27.05–39.10% and
10.41–25.65%. They condition on frozen model predictions and partitions, not on
retraining or new solvent splits. Relative-only test queries occur in only two
partitions (7 and 5 records), with no relative validation queries in either;
there is no independently selected five-partition relative-only estimate.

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

The paper's three principal outputs are SolvGNN alone, AnchorDelta on the same
assisted rows, and OOF-reference-based analytical correction. For each outer
split, five reference folds on training records support validation selection;
another five on training-plus-validation records support final test inference.
Each fold selects its epoch without using the held reference labels. Validation
then selects aggregation and blend. Seventeen of the 50 fold fits required
extension beyond 250 epochs; all ultimately stopped by validation patience.
The corrected SolvGNN mean RMSE is 0.561245. The older full and safeguarded
corrections in `solvgnn_deterministic_v3_*` tables use in-sample reference
predictions and are historical diagnostics (safeguarded mean RMSE 0.509786).
Graph compatibility shims are process-local; upstream files remain unchanged.

## External datasets

| Dataset | Cohort and measurement availability | Fitting and evaluation |
| :--- | :--- | :--- |
| Solv@TUM | 455 fixed target queries in carbon tetrachloride, chloroform, and hexadecane; 273 have any reference and 173 have at least three distinct reference solvents | Fit target-specific models on CombiSolv-Exp with external-solute separation. Non-target solvent measurements provide references. The archived prediction stage freezes outputs before the scoring join. This is a fixed external evaluation following method development, not a newly recruited prospective blind study. |
| dGsolvDB1 | 1,682 assisted records after source and exact-pair exclusions; 318 solutes and 30 target solvents | Fit on MNSol. Exclude CompSol/FreeSolv/Minnesota sources and exact canonical MNSol pairs. References are query-specific declared measurements; other queried records can supply references. The setting differs from MNSol's training-reference-only evaluation. |
| CompSol | 3,548 processed records selected from CombiSolv-Exp; seeds `71,97,113,131,149` | Solvent-group evaluation of a reference-assisted CatBoost difference pipeline against an independently validation-selected structure-only pipeline on matched eligible rows. |

Solv@TUM uses seeds `11,22,33,44,55`, 300-tree matched models, and fixed reference
aggregation (median for carbon tetrachloride, mean for the other targets).
dGsolvDB1 uses those five seeds, 500 ExtraTrees, a learned blend weight of 0.75,
and unblended mean analytical correction. Per-source and descriptor-distance
analyses compare the same query rows. Confidence intervals resample solute
clusters 10,000 times. No external test-label-fitted selector is used.
The available record establishes 0.75 as a fixed implementation weight, not as a
value demonstrably selected on MNSol validation before external-result inspection.
Equal-weight sensitivity at 0.25, 0.50, 0.75 and 1.00 is archived in
`results/tables/matched_comparisons/dgsolvdb1_weight_sensitivity.csv`; analytical
correction has lower ensemble RMSE at each nonzero matched weight.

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


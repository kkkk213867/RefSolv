# Matched comparison records

The direct conditional, AnchorDelta and paired-difference rows of
`mnsol_summary.csv` are the original matched-information fits. Its
`analytic_transport` row (mean assisted RMSE 0.581447) used reference predictions
from a model fitted on those records. It is an **in-sample historical diagnostic**.
The paper's principal analytical comparator is the nested out-of-fold version
in `../oof_analytical/mnsol_tree_summary.csv` (mean assisted RMSE 0.590991).
The `reference_prediction_protocol` column identifies the historical row.

The dGsolvDB1 equal-weight table is a post hoc sensitivity analysis of frozen
predictions. It does not provide evidence that the learned blend weight of 0.75
was selected on MNSol validation before external results were inspected.

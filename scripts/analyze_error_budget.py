"""Reproduce the observed squared-error decomposition without fitting a selector."""
from pathlib import Path
import numpy as np
import pandas as pd
from anchor_baselines import load_frame
from verify_external_results import solvatum_rows

ROOT = Path(__file__).resolve().parents[1]


def budget(target, learned, analytical):
    difference = learned - analytical
    values = {"learned_mse": np.mean((learned - target)**2),
              "analytical_mse": np.mean((analytical - target)**2),
              "update_cost": np.mean(difference**2),
              "alignment_term": 2 * np.mean((analytical - target) * difference)}
    values["learned_minus_analytical_mse"] = values["learned_mse"] - values["analytical_mse"]
    return values


def main():
    frame, _, _ = load_frame(ROOT / "data/raw/mnsol.csv")
    splits = []
    count = 0
    for seed in (47, 71, 97, 113, 131):
        predictions = pd.read_csv(ROOT / f"results/predictions/same_information_controls/mnsol/mnsol_seed{seed}_sameinfo_v1/predictions.csv.gz")
        predictions = predictions.loc[predictions.anchordelta_eligible & predictions.analytic_transport_eligible]
        count += len(predictions)
        splits.append(budget(frame.loc[predictions.row_index, "target"].to_numpy(),
                             predictions.anchordelta.to_numpy(), predictions.analytic_transport.to_numpy()))
    output = [{"cohort": "MNSol: equal-split average", "records": count,
               **{key: np.mean([s[key] for s in splits]) for key in splits[0]}}]
    rows = solvatum_rows()
    pivot = rows.pivot(index=["target", "external_id", "truth", "anchor_measurements", "distinct_anchor_solvents"],
                       columns="method", values="ensemble_prediction").reset_index()
    for description, mask in [("Solv@TUM: any reference", pivot.anchor_measurements > 0),
                              ("Solv@TUM: at least three references", pivot.distinct_anchor_solvents >= 3)]:
        selected = pivot.loc[mask]
        output.append({"cohort": description, "records": len(selected),
                       **budget(selected.truth.to_numpy(), selected.anchordelta.to_numpy(), selected.analytic_transport.to_numpy())})
    external = pd.read_csv(ROOT / "runs/tables/dgsolvdb1_zero_tune_multiseed_v1/ensemble_predictions.csv")
    external = external.loc[external.eligible]
    output.append({"cohort": "dGsolvDB1: declared references", "records": len(external),
                   **budget(external.target.to_numpy(), external.direct_delta.to_numpy(), external.base_residual.to_numpy())})
    actual = pd.DataFrame(output)
    expected = pd.read_csv(ROOT / "results/tables/diagnostics/observable_error_budget.csv")
    for key in output[0]:
        if key != "cohort" and not np.allclose(actual[key], expected[key], rtol=1e-10, atol=1e-10):
            raise AssertionError(f"Error-budget values changed: {key}")
    directory = ROOT / "runs/rebuilt_tables"
    directory.mkdir(parents=True, exist_ok=True)
    actual.to_csv(directory / "observable_error_budget.csv", index=False)
    print(actual.to_string(index=False))


if __name__ == "__main__":
    main()

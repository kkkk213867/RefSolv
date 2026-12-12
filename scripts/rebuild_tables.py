"""Create analysis CSVs from the preserved records and independently obtained labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from verify_results import verify_records
from verify_oof_results import verify_saved

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-external-labels", action="store_true")
    args = parser.parse_args()
    verify_records()
    verify_saved()
    directory = ROOT / "runs/rebuilt_tables"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (47, 71, 97, 113, 131):
        path = ROOT / f"results/records/same_information_controls/mnsol/mnsol_seed{seed}_sameinfo_v1/metrics.json"
        for method, values in json.loads(path.read_text())["methods"].items():
            rows.append({"seed": seed, "method": method, "coverage": values["coverage"],
                         "rmse": values["eligible_metrics"]["rmse"],
                         "mae": values["eligible_metrics"]["mae"],
                         "full_rmse": values["full_test_metrics_with_base_fallback"]["rmse"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "mnsol_per_split.csv", index=False)
    frame.groupby("method").agg({"rmse": ["mean", "std"], "mae": ["mean", "std"],
                                 "full_rmse": ["mean", "std"], "coverage": "mean"}).to_csv(directory / "mnsol_legacy_in_sample_summary.csv")
    for name in ("mnsol_tree", "solvgnn"):
        per_split = pd.read_csv(ROOT / f"results/tables/oof_analytical/{name}_per_split.csv")
        names = ("anchordelta", "analytical_oof") if name == "mnsol_tree" else ("anchordelta", "solvgnn_base", "analytical_oof")
        rebuilt = []
        for method in names:
            rebuilt.append({"method": method, "splits": len(per_split),
                            "rmse_mean": per_split[f"{method}_rmse"].mean(),
                            "rmse_sd": per_split[f"{method}_rmse"].std(ddof=1),
                            "mae_mean": per_split[f"{method}_mae"].mean(),
                            "mae_sd": per_split[f"{method}_mae"].std(ddof=1)})
        pd.DataFrame(rebuilt).to_csv(directory / f"{name}_oof_summary.csv", index=False)
    if args.with_external_labels:
        from fetch_data import digest
        sources = json.loads((ROOT / "configs/data_sources.json").read_text())
        path = ROOT / "data/raw/dgsolvdb1.csv"
        if digest(path) != sources["dgsolvdb1"]["sha256"]:
            raise RuntimeError("External label source does not match the registered version")
        source = pd.read_csv(path)
        from core_features import canonical
        members = []
        for seed in (11, 22, 33, 44, 55):
            member = pd.read_csv(ROOT / f"results/predictions/external_transfer/dgsolvdb1_zero_tune/seed{seed}_v1/predictions.csv.gz").sort_values("source_index").reset_index(drop=True)
            if members and not np.array_equal(member.source_index, members[0].source_index):
                raise RuntimeError("External prediction rows do not align across seeds")
            members.append(member)
        output = members[0][["source_index", "eligible"]].copy()
        output["target"] = source.loc[output.source_index, "dGsolv_avg [kcal/mol]"].to_numpy()
        output["solute"] = source.loc[output.source_index, "Solute SMILES"].map(canonical).to_numpy()
        output["solvent"] = source.loc[output.source_index, "Solvent SMILES"].map(canonical).to_numpy()
        for method in ["direct_base", "raw_anchor", "base_residual", "direct_delta"]:
            output[method] = np.mean([m[method].to_numpy() for m in members], axis=0)
        table = ROOT / "runs/tables/dgsolvdb1_zero_tune_multiseed_v1/ensemble_predictions.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(table, index=False)
    print("Rebuilt tables in runs/rebuilt_tables")


if __name__ == "__main__":
    main()

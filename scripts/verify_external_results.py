"""Score archived external predictions after reconstructing labels from registered sources."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

from core_features import regression_metrics
from prepare_solvatum import canonical_molecule, LOGK_TO_DG, sha256, EXPECTED_SDF_SHA256
from unlock_solvatum_labels import TARGET_PROPERTIES
from verify_results import close

ROOT = Path(__file__).resolve().parents[1]


def solvatum_rows():
    from rdkit import Chem
    source = ROOT / "data/raw/solvatum.sdf"
    if sha256(source) != EXPECTED_SDF_SHA256:
        raise RuntimeError("Solv@TUM source hash mismatch")
    structures = ROOT / "data/processed/solvatum/blind_target_structures.csv"
    if not structures.is_file():
        subprocess.run([sys.executable, str(ROOT / "scripts/prepare_solvatum.py"),
                        "--repo-root", str(ROOT)], check=True, stdout=subprocess.DEVNULL)
    metadata = pd.read_csv(structures)
    labels = []
    from runtime_paths import read_sdf
    for molecule in read_sdf(source):
        if molecule is None:
            continue
        for target, property_name in TARGET_PROPERTIES.items():
            if molecule.HasProp(property_name):
                labels.append({"target": target, "solute": canonical_molecule(molecule),
                               "truth": LOGK_TO_DG * float(molecule.GetProp(property_name))})
    aligned = metadata.merge(pd.DataFrame(labels), on=["target", "solute"], how="left", validate="many_to_one")
    if aligned.truth.isna().any() or len(aligned) != 455:
        raise RuntimeError("External labels could not be aligned to the fixed 455-query cohort")
    predictions = pd.read_csv(ROOT / "results/predictions/same_information_controls/solvatum/same_information_solvatum_v1/frozen_predictions.csv.gz")
    return predictions.merge(aligned[["target", "external_id", "truth"]], on=["target", "external_id"], validate="many_to_one")


def main():
    rows = solvatum_rows()
    expected = pd.read_csv(ROOT / "results/tables/matched_comparisons/solvatum_metrics.csv")
    checked = 0
    for _, reference in expected.iterrows():
        subset = rows.loc[rows.method == reference.method]
        if reference.target != "pooled":
            subset = subset.loc[subset.target == reference.target]
        if reference.scenario == "assisted_any_anchor":
            subset = subset.loc[subset.anchor_measurements > 0]
        elif reference.scenario == "assisted_at_least_3_anchor_solvents":
            subset = subset.loc[subset.distinct_anchor_solvents >= 3]
        else:
            raise RuntimeError("Unregistered scenario")
        if len(subset) != reference["count"]:
            raise AssertionError("External scenario count changed")
        scores = regression_metrics(subset.truth.to_numpy(), subset.ensemble_prediction.to_numpy())
        close(scores["rmse"], reference.ensemble_rmse, "Solv@TUM ensemble RMSE")
        close(scores["mae"], reference.ensemble_mae, "Solv@TUM ensemble MAE")
        checked += 1
    ensemble = ROOT / "runs/tables/dgsolvdb1_zero_tune_multiseed_v1/ensemble_predictions.csv"
    if not ensemble.is_file():
        subprocess.run([sys.executable, str(ROOT / "scripts/rebuild_tables.py"), "--with-external-labels"], check=True)
    external = pd.read_csv(ensemble)
    external = external.loc[external.eligible]
    metrics = {method: regression_metrics(external.target.to_numpy(), external[method].to_numpy())["rmse"]
               for method in ["direct_base", "direct_delta", "base_residual"]}
    print(json.dumps({"solvatum_endpoints_verified": checked, "dgsolvdb1_assisted_rows": len(external),
                      "dgsolvdb1_ensemble_rmse": metrics}, indent=2))


if __name__ == "__main__":
    main()


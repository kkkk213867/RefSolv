"""Recalculate tables from frozen records; optionally score prediction archives against source labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (47, 71, 97, 113, 131)


def close(actual, expected, label, tolerance=1e-10):
    if not np.isclose(actual, expected, rtol=tolerance, atol=tolerance):
        raise AssertionError(f"{label}: {actual} != {expected}")


def verify_records():
    rows = []
    for seed in SEEDS:
        directory = ROOT / f"results/records/same_information_controls/mnsol/mnsol_seed{seed}_sameinfo_v1"
        metrics = json.loads((directory / "metrics.json").read_text())
        decisions = json.loads((directory / "validation_decisions.json").read_text())
        if metrics["status"] != "complete":
            raise AssertionError("Incomplete result record")
        for method, result in metrics["methods"].items():
            if result["frozen_validation_decision"] != decisions["decisions"][method]:
                raise AssertionError("Evaluation decision differs from the validation checkpoint")
            rows.append({"seed": seed, "method": method,
                         "rmse": result["eligible_metrics"]["rmse"],
                         "mae": result["eligible_metrics"]["mae"]})
    per_seed = pd.DataFrame(rows)
    summary = pd.read_csv(ROOT / "results/tables/matched_comparisons/mnsol_summary.csv").set_index("method")
    for method, group in per_seed.groupby("method"):
        for metric in ("rmse", "mae"):
            for statistic in ("mean", "std"):
                close(getattr(group[metric], statistic)(),
                      summary.loc[method, f"eligible_{metric}_{statistic}"], f"{method}/{metric}/{statistic}")
    paired = per_seed.pivot(index="seed", columns="method", values="rmse")
    if not (paired["anchordelta"] < paired["direct_condition"]).all():
        raise AssertionError("The recorded five-split comparison changed")
    budget = pd.read_csv(ROOT / "results/tables/diagnostics/observable_error_budget.csv")
    if not np.allclose(budget["learned_minus_analytical_mse"],
                       budget["update_cost"] + budget["alignment_term"], atol=1e-12):
        raise AssertionError("Error-budget identity failed")
    return {"mnsol_splits": len(SEEDS), "matched_methods": len(summary),
            "validation_decisions_verified": 20, "error_budget_rows_verified": len(budget),
            "anchordelta_rmse_mean": float(paired["anchordelta"].mean()),
            "direct_condition_rmse_mean": float(paired["direct_condition"].mean())}


def verify_prediction_labels():
    from anchor_baselines import load_frame
    from core_features import SOURCE_SHA256, sha256, regression_metrics
    source = ROOT / "data/raw/mnsol.csv"
    if sha256(source) != SOURCE_SHA256:
        raise RuntimeError("MNSol source hash mismatch")
    frame, _, _ = load_frame(source)
    checked = 0
    for seed in SEEDS:
        for family, filename, metric_name in [("same_information_controls/mnsol", "predictions.csv", "metrics.json"),
                                               ("baselines/solvgnn", "predictions_v2.csv", "metrics_v2.json")]:
            tag = f"mnsol_seed{seed}_sameinfo_v1" if family.startswith("same") else f"seed{seed}_solvgnn_deterministic_v3"
            directory = f"{family}/{tag}"
            predictions = pd.read_csv(ROOT / f"results/predictions/{directory}/{filename}.gz")
            metrics = json.loads((ROOT / f"results/records/{directory}/{metric_name}").read_text())
            indices = predictions["row_index"].to_numpy(dtype=int)
            truth = frame.loc[indices, "target"].to_numpy(dtype=float)
            for method, expected in metrics["methods"].items():
                mask_name = method + "_eligible"
                mask = predictions[mask_name].to_numpy(dtype=bool) if mask_name in predictions else predictions["comparison_eligible"].to_numpy(dtype=bool)
                actual = regression_metrics(truth[mask], predictions.loc[mask, method].to_numpy(dtype=float))
                endpoint = expected["eligible_metrics"] if family.startswith("same") else expected["eligible_test"]
                for metric in ("rmse", "mae"):
                    close(actual[metric], endpoint[metric], f"{seed}/{method}/{metric}")
                checked += 1
    return checked


def verify_manifest():
    manifest = ROOT / "SHA256SUMS.json"
    if not manifest.exists():
        return 0
    entries = json.loads(manifest.read_text())
    for relative, expected in entries.items():
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Release checksum mismatch: {relative}")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-labels", action="store_true")
    args = parser.parse_args()
    result = verify_records()
    from verify_oof_results import verify_saved
    result.update(verify_saved(args.with_labels))
    result["files_hash_verified"] = verify_manifest()
    if args.with_labels:
        result["mnsol_prediction_endpoints_verified"] = verify_prediction_labels()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


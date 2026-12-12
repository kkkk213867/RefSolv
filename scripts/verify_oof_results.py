"""Verify the paper's principal OOF analytical comparisons from public archives.

Default checks need no experimental labels. --with-labels also recomputes each
RMSE and MAE after the registered MNSol source has been obtained locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (47, 71, 97, 113, 131)
SOURCE_SHA256 = "65a4d677fd58efbec00457772dcc9c1e3ec011daf42eae87f1ca219fbdc11467"
OOF = ROOT / "results"


def close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=1e-10, atol=1e-10):
        raise AssertionError(f"{label}: {actual} != {expected}")


def scores(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = np.asarray(prediction, dtype=float) - np.asarray(target, dtype=float)
    return {"rmse": float(np.sqrt(np.mean(error * error))),
            "mae": float(np.mean(np.abs(error)))}


def verify_saved(with_labels: bool = False) -> dict[str, float | int]:
    labels = None
    if with_labels:
        source = ROOT / "data/raw/mnsol.csv"
        if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
            raise RuntimeError("MNSol source hash mismatch")
        labels = pd.to_numeric(pd.read_csv(source)["DeltaGsolv"], errors="raise").to_numpy()

    verified = 0
    for family in ("mnsol_tree", "solvgnn"):
        per_split = pd.read_csv(OOF / f"tables/oof_analytical/{family}_per_split.csv")
        summary = pd.read_csv(OOF / f"tables/oof_analytical/{family}_summary.csv").set_index("method")
        if per_split.seed.tolist() != list(SEEDS):
            raise AssertionError(f"{family}: solvent split order changed")
        for seed in SEEDS:
            row = per_split.set_index("seed").loc[seed]
            record = json.loads((OOF / f"records/oof_analytical/{family}/seed{seed}.json").read_text())
            archived = OOF / f"predictions/oof_analytical/{family}/seed{seed}.csv.gz"
            if hashlib.sha256(archived.read_bytes()).hexdigest() != record["prediction_sha256"]:
                raise AssertionError(f"{family}/{seed}: prediction checksum mismatch")
            pred = pd.read_csv(archived)
            if {"target", "solute", "solvent", "experimental"} & set(pred):
                raise AssertionError(f"{family}/{seed}: measurement data in public archive")
            split = pd.read_csv(ROOT / f"splits/mnsol_seed{seed}.csv")
            expected_rows = split.loc[split.split.eq("test"), "row_index"].to_numpy(dtype=int)
            if not np.array_equal(pred.row_index.to_numpy(dtype=int), expected_rows):
                raise AssertionError(f"{family}/{seed}: test rows changed")
            mask = pred.eligible.to_numpy(dtype=bool)
            if int(mask.sum()) != record["n_assisted"] or int(mask.sum()) != int(row.n_assisted):
                raise AssertionError(f"{family}/{seed}: reference coverage changed")
            decision = record["selected_aggregation_blend"]
            if decision["aggregation"] != row.aggregation:
                raise AssertionError(f"{family}/{seed}: aggregation changed")
            close(float(decision["blend"]), float(row.blend), f"{family}/{seed}/blend")
            if family == "mnsol_tree":
                original = pd.read_csv(OOF / f"predictions/same_information_controls/mnsol/mnsol_seed{seed}_sameinfo_v1/predictions.csv.gz")
                comparisons = (("anchordelta", "anchordelta"), ("analytical_oof", "analytical_oof"))
                for item in ("train_fold_model_choices", "fit_fold_model_choices"):
                    if len(record[item]) != 5:
                        raise AssertionError(f"{family}/{seed}: incomplete nested fold selection")
                if not np.array_equal(mask, original.analytic_transport_eligible.to_numpy(dtype=bool)):
                    raise AssertionError(f"{family}/{seed}: reference eligibility changed")
                if not np.allclose(pred.base, original.strong_base, rtol=0, atol=1e-10):
                    raise AssertionError(f"{family}/{seed}: outer target model changed")
            else:
                original = pd.read_csv(OOF / f"predictions/baselines/solvgnn/seed{seed}_solvgnn_deterministic_v3/predictions_v2.csv.gz")
                comparisons = (("anchordelta", "anchordelta"), ("solvgnn_base", "solvgnn_base"),
                               ("analytical_oof", "analytical_oof"))
                if not np.array_equal(mask, original.comparison_eligible.to_numpy(dtype=bool)):
                    raise AssertionError(f"{family}/{seed}: matched query mask changed")
                if not np.allclose(pred.solvgnn_base, original.solvgnn, rtol=0, atol=1e-10):
                    raise AssertionError(f"{family}/{seed}: outer SolvGNN model changed")
            if not np.allclose(pred.anchordelta, original.anchordelta, rtol=0, atol=1e-10):
                raise AssertionError(f"{family}/{seed}: learned comparator changed")
            if labels is not None:
                target = labels[pred.row_index.to_numpy(dtype=int)][mask]
                for method, column in comparisons:
                    found = scores(target, pred.loc[mask, column])
                    for metric in ("rmse", "mae"):
                        close(found[metric], record["metrics"][method][metric],
                              f"{family}/{seed}/{method}/{metric}")
            for method, _ in comparisons:
                for metric in ("rmse", "mae"):
                    close(float(row[f"{method}_{metric}"]), record["metrics"][method][metric],
                          f"{family}/{seed}/{method}/{metric}")
            verified += 1
        for method in summary.index:
            for metric in ("rmse", "mae"):
                values = per_split[f"{method}_{metric}"]
                close(float(values.mean()), float(summary.loc[method, f"{metric}_mean"]),
                      f"{family}/{method}/{metric}/mean")
                close(float(values.std(ddof=1)), float(summary.loc[method, f"{metric}_sd"]),
                      f"{family}/{method}/{metric}/sd")

    tree = pd.read_csv(OOF / "tables/oof_analytical/mnsol_tree_summary.csv").set_index("method")
    graph = pd.read_csv(OOF / "tables/oof_analytical/solvgnn_summary.csv").set_index("method")
    close(float(tree.loc["analytical_oof", "rmse_mean"]), 0.5909913037623051, "paper/tree OOF")
    close(float(graph.loc["analytical_oof", "rmse_mean"]), 0.5612447624294982, "paper/SolvGNN OOF")
    convergence = pd.read_csv(OOF / "tables/oof_analytical/solvgnn_extended_convergence.csv")
    if len(convergence) != 17 or set(convergence.stop_reason) != {"early_stopping"}:
        raise AssertionError("SolvGNN convergence record is incomplete")
    sensitivity = pd.read_csv(OOF / "tables/matched_comparisons/dgsolvdb1_weight_sensitivity.csv")
    for weight in (0.25, 0.5, 0.75, 1.0):
        selected = sensitivity.loc[np.isclose(sensitivity.weight, weight)].set_index("method")
        if not selected.loc["analytical", "ensemble_rmse"] < selected.loc["learned", "ensemble_rmse"]:
            raise AssertionError(f"dGsolvDB1 matched-weight ordering changed at {weight}")
    return {"oof_split_records_verified": verified,
            "mnsol_tree_oof_rmse": float(tree.loc["analytical_oof", "rmse_mean"]),
            "solvgnn_oof_rmse": float(graph.loc["analytical_oof", "rmse_mean"]),
            "solvgnn_extended_folds_verified": len(convergence),
            "label_scores_recomputed": 0 if labels is None else 25}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-labels", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_saved(args.with_labels), indent=2))

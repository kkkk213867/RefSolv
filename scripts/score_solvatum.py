from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_features import atomic_csv, atomic_json, regression_metrics, sha256


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 22, 33, 44, 55)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="same_information_solvatum_v1")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-alignment", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    run_dir = root / "runs/same_information_controls/solvatum" / args.run_tag
    prediction_path = run_dir / "frozen_predictions.csv"
    config = json.loads((run_dir / "frozen_config.json").read_text(encoding="utf-8"))
    if config["prediction_sha256"] != sha256(prediction_path):
        raise RuntimeError("frozen prediction hash mismatch")
    preflight = {
        "status": "audit_only" if args.audit_only else "aligning_labels",
        "prediction_sha256": config["prediction_sha256"],
        "external_target_values_read_during_prediction": False,
    }
    atomic_json(run_dir / "evaluation_preflight.json", preflight)
    if args.audit_only:
        print(json.dumps(preflight, indent=2, sort_keys=True))
        return
    predictions = pd.read_csv(prediction_path)
    labels = pd.read_csv(
        root / "runs/external_holdout/solvatum_multitarget_frozen_v1/unlocked_aligned_rows.csv"
    )[["target", "external_id", "solute", "target_dg_kcal_mol"]]
    aligned = predictions.merge(
        labels,
        on=["target", "external_id", "solute"],
        how="left",
        validate="many_to_one",
    )
    if aligned["target_dg_kcal_mol"].isna().any():
        raise RuntimeError("label alignment failed")
    aligned_path = run_dir / "aligned_predictions.csv"
    atomic_csv(aligned_path, aligned)
    marker = run_dir / "injected_alignment_failure_seen.txt"
    if args.fault_after_alignment and not marker.exists():
        marker.write_text(sha256(aligned_path) + "\n", encoding="utf-8")
        raise SystemExit(42)
    rows = []
    for target_name in [*sorted(aligned["target"].unique()), "pooled"]:
        frame = aligned if target_name == "pooled" else aligned.loc[aligned["target"] == target_name]
        for scenario, mask in {
            "assisted_any_anchor": frame["anchor_measurements"].to_numpy(dtype=int) > 0,
            "assisted_at_least_3_anchor_solvents": frame["distinct_anchor_solvents"].to_numpy(dtype=int) >= 3,
        }.items():
            if mask.sum() < 10:
                continue
            selected = frame.loc[mask]
            for method, method_frame in selected.groupby("method", sort=True):
                target = method_frame["target_dg_kcal_mol"].to_numpy(dtype=np.float64)
                seed_metrics = [
                    regression_metrics(target, method_frame[f"seed_{seed}"].to_numpy(dtype=float))
                    for seed in SEEDS
                ]
                ensemble = regression_metrics(
                    target, method_frame["ensemble_prediction"].to_numpy(dtype=float)
                )
                rows.append({
                    "target": target_name,
                    "scenario": scenario,
                    "method": method,
                    "count": int(len(method_frame)),
                    "seed_rmse_mean": float(np.mean([x["rmse"] for x in seed_metrics])),
                    "seed_rmse_std": float(np.std([x["rmse"] for x in seed_metrics], ddof=1)),
                    "seed_mae_mean": float(np.mean([x["mae"] for x in seed_metrics])),
                    "seed_mae_std": float(np.std([x["mae"] for x in seed_metrics], ddof=1)),
                    "ensemble_rmse": ensemble["rmse"],
                    "ensemble_mae": ensemble["mae"],
                })
    table = pd.DataFrame(rows)
    table["rank"] = table.groupby(["target", "scenario"])["ensemble_rmse"].rank(method="min")
    metrics_path = run_dir / "metrics.csv"
    atomic_csv(metrics_path, table)
    summary = {
        "status": "complete",
        "prediction_sha256": config["prediction_sha256"],
        "aligned_sha256": sha256(aligned_path),
        "metrics_sha256": sha256(metrics_path),
        "external_target_values_read_during_prediction": False,
        "external_target_values_read_during_evaluation": True,
    }
    atomic_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

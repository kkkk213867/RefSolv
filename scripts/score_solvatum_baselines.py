from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PREDICTION_SHA256 = "dea8f865ab27dd0a5382d1fe7963261b6fa746784e261a6f3c62b1332773c203"
SEEDS = (11, 22, 33, 44, 55)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(target - prediction))))


def mae(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(target - prediction)))


def paired_bootstrap(
    target: np.ndarray,
    competitor: np.ndarray,
    proposed: np.ndarray,
    samples: int = 10000,
    seed: int = 20261102,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    improvements = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        chosen = rng.integers(0, len(target), size=len(target))
        improvements[index] = rmse(target[chosen], competitor[chosen]) - rmse(
            target[chosen], proposed[chosen]
        )
    return {
        "absolute_rmse_improvement": rmse(target, competitor) - rmse(target, proposed),
        "ci95_low": float(np.quantile(improvements, 0.025)),
        "ci95_high": float(np.quantile(improvements, 0.975)),
        "probability_improvement_gt_0": float(np.mean(improvements > 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="solvatum_same_protocol_baselines_v1")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-alignment", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    run_dir = root / "runs/external_holdout" / args.run_tag
    prediction_path = run_dir / "frozen_baseline_predictions.csv"
    label_path = (
        root
        / "runs/external_holdout/solvatum_multitarget_frozen_v1/unlocked_aligned_rows.csv"
    )
    from frozen_reference import verify_frozen
    if not verify_frozen(root, prediction_path, "external_holdout/solvatum_same_protocol_baselines_v1/frozen_baseline_predictions.csv.gz", EXPECTED_PREDICTION_SHA256):
        raise RuntimeError("same-protocol prediction hash changed")
    predictions = pd.read_csv(prediction_path)
    preflight = {
        "status": "audit_only" if args.audit_only else "aligning_unlocked_labels",
        "prediction_sha256": sha256(prediction_path),
        "prediction_rows": len(predictions),
        "methods": sorted(predictions["method"].unique().tolist()),
        "targets": predictions.groupby("target")["external_id"].nunique().to_dict(),
        "external_target_values_read_during_prediction": False,
    }
    atomic_json(run_dir / "evaluation_preflight.json", preflight)
    if args.audit_only:
        print(json.dumps(preflight, indent=2))
        return
    labels = pd.read_csv(label_path)[
        ["target", "external_id", "solute", "target_dg_kcal_mol"]
    ]
    aligned = predictions.merge(
        labels,
        on=["target", "external_id", "solute"],
        how="left",
        validate="many_to_one",
    )
    if aligned["target_dg_kcal_mol"].isna().any():
        raise RuntimeError("same-protocol predictions failed to align")
    aligned_path = run_dir / "aligned_predictions.csv"
    atomic_csv(aligned_path, aligned)
    marker = run_dir / "injected_alignment_failure_seen.txt"
    if args.fault_after_alignment and not marker.exists():
        marker.write_text(sha256(aligned_path) + "\n", encoding="utf-8")
        raise SystemExit(42)

    table_rows = []
    comparisons: dict[str, object] = {}
    targets = list(sorted(aligned["target"].unique())) + ["pooled"]
    for target_name in targets:
        target_frame = (
            aligned if target_name == "pooled" else aligned.loc[aligned["target"] == target_name]
        )
        scenarios = {
            "all": np.ones(len(target_frame), dtype=bool),
            "assisted_any_anchor": target_frame["anchor_measurements"].to_numpy(dtype=int) > 0,
            "assisted_at_least_3_anchor_solvents": target_frame[
                "distinct_anchor_solvents"
            ].to_numpy(dtype=int)
            >= 3,
        }
        for scenario, mask in scenarios.items():
            if mask.sum() < 10:
                continue
            scenario_frame = target_frame.loc[mask]
            for method, method_frame in scenario_frame.groupby("method", sort=True):
                target = method_frame["target_dg_kcal_mol"].to_numpy(dtype=np.float64)
                seed_rmse = [
                    rmse(target, method_frame[f"seed_{seed}"].to_numpy(dtype=np.float64))
                    for seed in SEEDS
                ]
                seed_mae = [
                    mae(target, method_frame[f"seed_{seed}"].to_numpy(dtype=np.float64))
                    for seed in SEEDS
                ]
                table_rows.append(
                    {
                        "target": target_name,
                        "scenario": scenario,
                        "method": method,
                        "count": len(method_frame),
                        "seed_rmse_mean": float(np.mean(seed_rmse)),
                        "seed_rmse_std": float(np.std(seed_rmse, ddof=1)),
                        "seed_mae_mean": float(np.mean(seed_mae)),
                        "seed_mae_std": float(np.std(seed_mae, ddof=1)),
                        "ensemble_rmse": rmse(
                            target,
                            method_frame["ensemble_prediction"].to_numpy(dtype=np.float64),
                        ),
                        "ensemble_mae": mae(
                            target,
                            method_frame["ensemble_prediction"].to_numpy(dtype=np.float64),
                        ),
                    }
                )
    table = pd.DataFrame(table_rows)
    table["rank_by_ensemble_rmse"] = table.groupby(["target", "scenario"])[
        "ensemble_rmse"
    ].rank(method="min")
    atomic_csv(run_dir / "same_protocol_metrics.csv", table)

    for target_name in targets:
        key = f"{target_name}/assisted_any_anchor"
        selected = table.loc[
            (table["target"] == target_name)
            & (table["scenario"] == "assisted_any_anchor")
        ].sort_values("ensemble_rmse")
        proposed = selected.loc[selected["method"] == "anchor_catboost"].iloc[0]
        competitor = selected.loc[selected["method"] != "anchor_catboost"].iloc[0]
        frame = aligned if target_name == "pooled" else aligned.loc[aligned["target"] == target_name]
        frame = frame.loc[frame["anchor_measurements"] > 0]
        proposed_rows = frame.loc[frame["method"] == "anchor_catboost"].sort_values("external_id")
        competitor_rows = frame.loc[frame["method"] == competitor["method"]].sort_values(
            "external_id"
        )
        target = proposed_rows["target_dg_kcal_mol"].to_numpy(dtype=np.float64)
        comparisons[key] = {
            "proposed_method": "anchor_catboost",
            "proposed_ensemble_rmse": float(proposed["ensemble_rmse"]),
            "strongest_other_method": competitor["method"],
            "strongest_other_ensemble_rmse": float(competitor["ensemble_rmse"]),
            "proposed_rank": int(proposed["rank_by_ensemble_rmse"]),
            "paired_bootstrap": paired_bootstrap(
                target,
                competitor_rows["ensemble_prediction"].to_numpy(dtype=np.float64),
                proposed_rows["ensemble_prediction"].to_numpy(dtype=np.float64),
            ),
        }
    result = {
        "status": "complete",
        "protocol": "ten self-rerun methods on identical frozen Solv@TUM target splits",
        "prediction_sha256": sha256(prediction_path),
        "comparisons": comparisons,
        "external_target_values_read_during_prediction": False,
        "external_target_values_read_during_evaluation": True,
    }
    atomic_json(run_dir / "same_protocol_summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

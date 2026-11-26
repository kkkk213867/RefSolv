from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FROZEN_SHA256 = "b374de78371179ecad0e276b20b490dd11fad7e258e6ca8d5b237e871927aa22"
SEEDS = (11, 22, 33, 44, 55)
TARGETS = ("hexadecane", "carbon_tetrachloride", "chloroform")
AGGREGATION = {
    "hexadecane": "mean",
    "carbon_tetrachloride": "median",
    "chloroform": "mean",
}
METHODS = (
    "train_mean",
    "ridge_ecfp",
    "random_forest_ecfp",
    "extra_trees_ecfp",
    "catboost_ecfp",
    "anchor_ridge",
    "anchor_huber_compact",
    "anchor_random_forest",
    "anchor_extra_trees",
    "anchor_catboost",
)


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


def aggregate(
    solute_indices: np.ndarray,
    pair_predictions: np.ndarray,
    solute_count: int,
    method: str,
) -> np.ndarray:
    output = np.full(solute_count, np.nan, dtype=np.float64)
    for index in range(solute_count):
        values = pair_predictions[solute_indices == index]
        if len(values):
            output[index] = float(np.median(values) if method == "median" else np.mean(values))
    return output


def compact_pair_features(
    solute_x: np.ndarray,
    solvent_x: np.ndarray,
    anchor: np.ndarray,
    base: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        [solute_x[:, -10:], solvent_x[:, -10:], anchor, base, anchor - base]
    ).astype(np.float64)


def full_pair_features(
    solute_x: np.ndarray,
    solvent_x: np.ndarray,
    anchor: np.ndarray,
    base: np.ndarray,
) -> np.ndarray:
    return np.column_stack([solute_x, solvent_x, anchor, base, anchor - base]).astype(
        np.float32
    )


def apply_anchor_residual(
    external_base: np.ndarray,
    ext_pair_index: np.ndarray,
    pair_residual: np.ndarray,
    aggregation: str,
) -> np.ndarray:
    prediction = external_base.copy()
    residual = aggregate(ext_pair_index, pair_residual, len(prediction), aggregation)
    available = np.isfinite(residual)
    prediction[available] += residual[available]
    return prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="solvatum_same_protocol_baselines_v1")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--trees", type=int, default=150)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-targets", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 50 <= args.trees <= 500:
        raise SystemExit("invalid resource request")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    source_dir = root / "runs/external_holdout/solvatum_multitarget_frozen_v1"
    frozen_path = source_dir / "frozen_external_predictions.csv"
    from frozen_reference import verify_frozen
    if not verify_frozen(root, frozen_path, "external_holdout/solvatum_multitarget_frozen_v1/frozen_external_predictions.csv.gz", EXPECTED_FROZEN_SHA256):
        raise RuntimeError("frozen external predictions changed")
    run_dir = root / "runs/external_holdout" / args.run_tag
    manifest = {
        "status": "audit_only" if args.audit_only else "running",
        "device": "cpu",
        "threads": args.threads,
        "trees": args.trees,
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "frozen_reference_sha256": sha256(frozen_path),
        "external_target_values_read": False,
        "hyperparameters_selected_without_external_labels": True,
    }
    atomic_json(run_dir / "manifest.json", manifest)
    if args.audit_only:
        print(json.dumps(manifest, indent=2))
        return

    frozen = pd.read_csv(frozen_path)
    outputs = []
    completed_targets = 0
    for target in TARGETS:
        checkpoint = run_dir / f"predictions_{target}.csv"
        if checkpoint.exists():
            outputs.append(pd.read_csv(checkpoint))
            completed_targets += 1
            continue
        feature_path = source_dir / target / "features.npz"
        state = np.load(feature_path)
        train_x = state["train_x"]
        train_y = state["train_y"]
        pair_index = state["train_pair_index"].astype(int)
        train_pair_base = np.load(source_dir / target / "base_oof.npz")["base_oof"]
        train_pair_full = full_pair_features(
            state["train_pair_solute_x"],
            state["train_pair_solvent_x"],
            state["train_pair_anchor"],
            train_pair_base[pair_index],
        )
        train_pair_compact = compact_pair_features(
            state["train_pair_solute_x"],
            state["train_pair_solvent_x"],
            state["train_pair_anchor"],
            train_pair_base[pair_index],
        )
        pair_target = train_y[pair_index] - train_pair_base[pair_index]
        pair_weight = state["train_pair_weight"]
        ext_pair_index = state["ext_pair_index"].astype(int)
        target_frozen = frozen.loc[frozen["target"] == target].reset_index(drop=True)
        if len(target_frozen) != len(state["external_x"]):
            raise RuntimeError(f"frozen rows do not align for {target}")

        ridge_target = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge_target.fit(train_x, train_y)
        ridge_prediction = ridge_target.predict(state["external_x"])
        ridge_pair = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge_pair.fit(train_pair_full, pair_target, ridge__sample_weight=pair_weight)
        huber_pair = make_pipeline(
            RobustScaler(), HuberRegressor(epsilon=1.5, alpha=0.1, max_iter=1000)
        )
        huber_pair.fit(train_pair_compact, pair_target, huberregressor__sample_weight=pair_weight)
        method_members: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
        for seed in SEEDS:
            external_base = target_frozen[f"base_seed_{seed}"].to_numpy(dtype=np.float64)
            method_members["train_mean"].append(
                np.full(len(target_frozen), float(np.mean(train_y)), dtype=np.float64)
            )
            method_members["ridge_ecfp"].append(ridge_prediction.copy())
            rf_target = RandomForestRegressor(
                n_estimators=args.trees,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=args.threads,
            )
            rf_target.fit(train_x, train_y)
            method_members["random_forest_ecfp"].append(rf_target.predict(state["external_x"]))
            et_target = ExtraTreesRegressor(
                n_estimators=args.trees,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=args.threads,
            )
            et_target.fit(train_x, train_y)
            method_members["extra_trees_ecfp"].append(et_target.predict(state["external_x"]))
            method_members["catboost_ecfp"].append(external_base)
            ext_pair_full = full_pair_features(
                state["ext_pair_solute_x"],
                state["ext_pair_solvent_x"],
                state["ext_pair_anchor"],
                external_base[ext_pair_index],
            )
            ext_pair_compact = compact_pair_features(
                state["ext_pair_solute_x"],
                state["ext_pair_solvent_x"],
                state["ext_pair_anchor"],
                external_base[ext_pair_index],
            )
            method_members["anchor_ridge"].append(
                apply_anchor_residual(
                    external_base,
                    ext_pair_index,
                    ridge_pair.predict(ext_pair_full),
                    AGGREGATION[target],
                )
            )
            method_members["anchor_huber_compact"].append(
                apply_anchor_residual(
                    external_base,
                    ext_pair_index,
                    huber_pair.predict(ext_pair_compact),
                    AGGREGATION[target],
                )
            )
            rf_pair = RandomForestRegressor(
                n_estimators=args.trees,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=args.threads,
            )
            rf_pair.fit(train_pair_full, pair_target, sample_weight=pair_weight)
            method_members["anchor_random_forest"].append(
                apply_anchor_residual(
                    external_base,
                    ext_pair_index,
                    rf_pair.predict(ext_pair_full),
                    AGGREGATION[target],
                )
            )
            et_pair = ExtraTreesRegressor(
                n_estimators=args.trees,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=args.threads,
            )
            et_pair.fit(train_pair_full, pair_target, sample_weight=pair_weight)
            method_members["anchor_extra_trees"].append(
                apply_anchor_residual(
                    external_base,
                    ext_pair_index,
                    et_pair.predict(ext_pair_full),
                    AGGREGATION[target],
                )
            )
            method_members["anchor_catboost"].append(
                target_frozen[f"seed_{seed}"].to_numpy(dtype=np.float64)
            )
        metadata = target_frozen[
            [
                "target",
                "external_id",
                "solute",
                "anchor_measurements",
                "distinct_anchor_solvents",
            ]
        ]
        target_rows = []
        for method in METHODS:
            row = metadata.copy()
            row["method"] = method
            for seed, prediction in zip(SEEDS, method_members[method]):
                row[f"seed_{seed}"] = prediction
            row["ensemble_prediction"] = np.column_stack(method_members[method]).mean(axis=1)
            target_rows.append(row)
        target_output = pd.concat(target_rows, ignore_index=True)
        atomic_csv(checkpoint, target_output)
        outputs.append(target_output)
        completed_targets += 1
        atomic_json(
            run_dir / "state.json",
            {"status": "running", "completed_targets": completed_targets, "last_target": target},
        )
        marker = run_dir / "injected_target_failure_seen.txt"
        if (
            args.fault_after_targets is not None
            and completed_targets >= args.fault_after_targets
            and not marker.exists()
        ):
            marker.write_text(f"target={target}\n", encoding="utf-8")
            raise SystemExit(42)
    output = pd.concat(outputs, ignore_index=True)
    prediction_path = run_dir / "frozen_baseline_predictions.csv"
    atomic_csv(prediction_path, output)
    result = {
        **manifest,
        "status": "frozen_complete",
        "rows": len(output),
        "prediction_sha256": sha256(prediction_path),
        "external_target_values_read": False,
    }
    atomic_json(run_dir / "frozen_config.json", result)
    atomic_json(run_dir / "manifest.json", result)
    atomic_json(run_dir / "state.json", {"status": "frozen_complete", "completed_targets": 3})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

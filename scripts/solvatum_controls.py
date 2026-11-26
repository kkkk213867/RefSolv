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
TARGETS = ("hexadecane", "carbon_tetrachloride", "chloroform")
SEEDS = (11, 22, 33, 44, 55)
AGGREGATION = {
    "hexadecane": "mean",
    "carbon_tetrachloride": "median",
    "chloroform": "mean",
}
METHODS = (
    "direct_delta_ridge",
    "direct_delta_huber",
    "direct_delta_random_forest",
    "direct_delta_extra_trees",
    "direct_delta_catboost",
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


def full_pair_features(state: np.lib.npyio.NpzFile, prefix: str) -> np.ndarray:
    return np.column_stack(
        [
            state[f"{prefix}_pair_solute_x"],
            state[f"{prefix}_pair_solvent_x"],
            state[f"{prefix}_pair_anchor"],
        ]
    ).astype(np.float32)


def compact_pair_features(state: np.lib.npyio.NpzFile, prefix: str) -> np.ndarray:
    return np.column_stack(
        [
            state[f"{prefix}_pair_solute_x"][:, -10:],
            state[f"{prefix}_pair_solvent_x"][:, -10:],
            state[f"{prefix}_pair_anchor"],
        ]
    ).astype(np.float64)


def add_anchor_and_aggregate(
    pair_delta: np.ndarray,
    pair_anchor: np.ndarray,
    pair_index: np.ndarray,
    row_count: int,
    aggregation: str,
) -> np.ndarray:
    return aggregate(pair_index, pair_anchor + pair_delta, row_count, aggregation)


def catboost(seed: int, threads: int, iterations: int):
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=iterations,
        depth=6,
        learning_rate=0.035,
        l2_leaf_reg=10.0,
        random_strength=0.3,
        loss_function="RMSE",
        random_seed=seed,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="solvatum_direct_delta_v1")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-targets", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16:
        raise SystemExit("threads must be between 1 and 16")
    if not 50 <= args.trees <= 500 or not 50 <= args.iterations <= 600:
        raise SystemExit("invalid bounded model request")

    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(args.threads),
            "MKL_NUM_THREADS": str(args.threads),
            "OPENBLAS_NUM_THREADS": str(args.threads),
        }
    )
    source_dir = root / "runs/external_holdout/solvatum_multitarget_frozen_v1"
    frozen_path = source_dir / "frozen_external_predictions.csv"
    from frozen_reference import verify_frozen
    if not verify_frozen(root, frozen_path, "external_holdout/solvatum_multitarget_frozen_v1/frozen_external_predictions.csv.gz", EXPECTED_FROZEN_SHA256):
        raise RuntimeError("frozen Solv@TUM source changed")
    run_dir = root / "runs/external_holdout" / args.run_tag
    manifest = {
        "status": "audit_only" if args.audit_only else "running",
        "protocol": "direct target-minus-anchor delta; identical anchor labels for all methods",
        "device": "cpu",
        "gpu_visible": False,
        "threads": args.threads,
        "trees": args.trees,
        "iterations": args.iterations,
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "aggregation": AGGREGATION,
        "frozen_reference_sha256": sha256(frozen_path),
        "external_target_values_read": False,
    }
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        comparable = lambda item: {k: v for k, v in item.items() if k != "status"}
        if comparable(previous) != comparable(manifest):
            raise SystemExit("Refusing configuration change after checkpoint")
    else:
        atomic_json(config_path, manifest)
    atomic_json(run_dir / "manifest.json", manifest)
    if args.audit_only:
        print(json.dumps(manifest, indent=2))
        return

    frozen = pd.read_csv(frozen_path)
    outputs: list[pd.DataFrame] = []
    completed = 0
    for target in TARGETS:
        checkpoint = run_dir / f"predictions_{target}.csv"
        if checkpoint.exists():
            outputs.append(pd.read_csv(checkpoint))
            completed += 1
            continue
        state = np.load(source_dir / target / "features.npz")
        train_pair_x = full_pair_features(state, "train")
        train_pair_compact = compact_pair_features(state, "train")
        pair_index = state["train_pair_index"].astype(int)
        pair_target = state["train_y"][pair_index] - state["train_pair_anchor"]
        pair_weight = state["train_pair_weight"]
        ext_pair_x = full_pair_features(state, "ext")
        ext_pair_compact = compact_pair_features(state, "ext")
        ext_pair_index = state["ext_pair_index"].astype(int)
        ext_anchor = state["ext_pair_anchor"].astype(np.float64)
        target_frozen = frozen.loc[frozen["target"] == target].reset_index(drop=True)
        if len(target_frozen) != len(state["external_x"]):
            raise RuntimeError(f"frozen rows do not align for {target}")

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(train_pair_x, pair_target, ridge__sample_weight=pair_weight)
        huber = make_pipeline(
            RobustScaler(), HuberRegressor(epsilon=1.5, alpha=0.1, max_iter=1000)
        )
        huber.fit(train_pair_compact, pair_target, huberregressor__sample_weight=pair_weight)
        deterministic = {
            "direct_delta_ridge": ridge.predict(ext_pair_x),
            "direct_delta_huber": huber.predict(ext_pair_compact),
        }
        members: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
        for seed in SEEDS:
            random_forest = RandomForestRegressor(
                n_estimators=args.trees,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=args.threads,
            )
            extra_trees = ExtraTreesRegressor(
                n_estimators=args.trees,
                max_features=0.7,
                min_samples_leaf=1,
                random_state=seed,
                n_jobs=args.threads,
            )
            direct_catboost = catboost(seed, args.threads, args.iterations)
            for model in (random_forest, extra_trees, direct_catboost):
                model.fit(train_pair_x, pair_target, sample_weight=pair_weight)
            pair_predictions = {
                **deterministic,
                "direct_delta_random_forest": random_forest.predict(ext_pair_x),
                "direct_delta_extra_trees": extra_trees.predict(ext_pair_x),
                "direct_delta_catboost": direct_catboost.predict(ext_pair_x),
            }
            for method, pair_delta in pair_predictions.items():
                members[method].append(
                    add_anchor_and_aggregate(
                        np.asarray(pair_delta, dtype=np.float64),
                        ext_anchor,
                        ext_pair_index,
                        len(target_frozen),
                        AGGREGATION[target],
                    )
                )

        metadata = target_frozen[
            ["target", "external_id", "solute", "anchor_measurements", "distinct_anchor_solvents"]
        ]
        target_rows = []
        for method, predictions in members.items():
            row = metadata.copy()
            row["method"] = method
            for seed, prediction in zip(SEEDS, predictions):
                row[f"seed_{seed}"] = prediction
            row["ensemble_prediction"] = np.column_stack(predictions).mean(axis=1)
            target_rows.append(row)
        output = pd.concat(target_rows, ignore_index=True)
        atomic_csv(checkpoint, output)
        outputs.append(output)
        completed += 1
        atomic_json(
            run_dir / "state.json",
            {"status": "running", "completed_targets": completed, "last_target": target},
        )
        marker = run_dir / "injected_target_failure_seen.txt"
        if (
            args.fault_after_targets is not None
            and completed >= args.fault_after_targets
            and not marker.exists()
        ):
            marker.write_text(f"target={target}\n", encoding="utf-8")
            raise SystemExit(42)

    predictions_path = run_dir / "frozen_direct_delta_predictions.csv"
    atomic_csv(predictions_path, pd.concat(outputs, ignore_index=True))
    result = {
        **manifest,
        "status": "frozen_complete",
        "prediction_sha256": sha256(predictions_path),
        "external_target_values_read": False,
    }
    atomic_json(run_dir / "frozen_config.json", result)
    atomic_json(run_dir / "manifest.json", result)
    atomic_json(run_dir / "state.json", {"status": "frozen_complete", "completed_targets": 3})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

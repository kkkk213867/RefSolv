from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_features import (
    SOLUTE_SURFACE,
    SOLVENT_PHYSICS,
    atomic_csv,
    atomic_json,
    canonical,
    catboost,
    group_random_split,
    molecule_features,
    regression_metrics,
    sha256,
)


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
MNSOL_SHA256 = "65a4d677fd58efbec00457772dcc9c1e3ec011daf42eae87f1ca219fbdc11467"
COMPSOL_CACHE_SHA256 = "ccc6f94e3b89298be293c311e97d18ec9ab989c84ddac387677ef46c4ec80498"


def completed_checkpoint(run_dir: Path) -> dict[str, object] | None:
    metric_path = run_dir / "metrics.json"
    prediction_path = run_dir / "predictions.csv"
    if not metric_path.exists():
        return None
    result = json.loads(metric_path.read_text(encoding="utf-8"))
    if result.get("status") != "complete" or not prediction_path.exists():
        raise RuntimeError("incomplete checkpoint cannot be resumed")
    if result.get("prediction_sha256") != sha256(prediction_path):
        raise RuntimeError("checkpoint prediction hash mismatch")
    return result


def load_dataset(root: Path, name: str) -> tuple[pd.DataFrame, np.ndarray, Path]:
    if name == "mnsol":
        source = root / "data/raw/mnsol.csv"
        if sha256(source) != MNSOL_SHA256:
            raise RuntimeError("MNSol source hash mismatch")
        required = ["SMILES1", "SMILES2", "DeltaGsolv", "type", *SOLVENT_PHYSICS, *SOLUTE_SURFACE]
        frame = pd.read_csv(source, usecols=required)
        frame["solute"] = frame["SMILES1"].map(canonical)
        frame["solvent"] = frame["SMILES2"].map(canonical)
        frame["target"] = pd.to_numeric(frame["DeltaGsolv"], errors="coerce")
        for column in [*SOLVENT_PHYSICS, *SOLUTE_SURFACE]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["solute", "solvent", "target", *SOLVENT_PHYSICS, *SOLUTE_SURFACE]).reset_index(drop=True)
        frame["is_relative"] = frame["type"].astype(str).str.lower().eq("rel").astype(np.float32)
        extra = frame[[*SOLVENT_PHYSICS, *SOLUTE_SURFACE, "is_relative"]].to_numpy(dtype=np.float32)
        anchor_root = root / "runs/ood/mnsol_anchor_ood_confirm_v2"
    else:
        source = root / "runs/cache/compsol_source_cache.csv"
        if sha256(source) != COMPSOL_CACHE_SHA256:
            raise RuntimeError("CompSol cache hash mismatch")
        frame = pd.read_csv(source)
        extra = np.empty((len(frame), 0), dtype=np.float32)
        anchor_root = root / "runs/ood"
    features = np.column_stack([
        molecule_features(frame["solute"].tolist(), 512),
        molecule_features(frame["solvent"].tolist(), 128),
        extra,
    ]).astype(np.float32)
    return frame, features, anchor_root


def model_factories(seed: int, threads: int, iterations: int):
    return {
        "ridge_10": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=400, max_features=0.7, min_samples_leaf=1,
            random_state=seed, n_jobs=threads,
        ),
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=400, max_features=0.7, min_samples_leaf=1,
            random_state=seed, n_jobs=threads,
        ),
        "hist_gradient": lambda: HistGradientBoostingRegressor(
            max_iter=iterations, learning_rate=0.05, l2_regularization=10.0,
            max_leaf_nodes=31, random_state=seed,
        ),
        "catboost": lambda: catboost(seed, threads, iterations),
    }


def choose_candidate(target: np.ndarray, predictions: dict[str, np.ndarray]) -> tuple[str, dict[str, float]]:
    candidates = dict(predictions)
    candidates["ensemble_catboost_extra_trees"] = np.mean(
        np.column_stack([predictions["catboost"], predictions["extra_trees"]]), axis=1
    )
    candidates["ensemble_all_trees"] = np.mean(
        np.column_stack([predictions[name] for name in ("random_forest", "extra_trees", "hist_gradient", "catboost")]), axis=1
    )
    scores = {name: regression_metrics(target, prediction)["rmse"] for name, prediction in candidates.items()}
    return min(scores, key=scores.get), scores


def combine(name: str, predictions: dict[str, np.ndarray]) -> np.ndarray:
    if name == "ensemble_catboost_extra_trees":
        members = ("catboost", "extra_trees")
    elif name == "ensemble_all_trees":
        members = ("random_forest", "extra_trees", "hist_gradient", "catboost")
    else:
        return predictions[name]
    return np.mean(np.column_stack([predictions[member] for member in members]), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mnsol", "compsol"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-result", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 50 <= args.iterations <= 600:
        raise SystemExit("invalid bounded CPU request")
    run_dir = root / "runs/baselines" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "dataset": args.dataset, "seed": args.seed, "threads": args.threads,
        "iterations": args.iterations, "device": "cpu", "gpu_visible": False,
        "protocol": "unseen-solvent 8:1:1; validation-only strong-base selection; same eligible anchor rows",
        "gate": "anchor RMSE >=10% below validation-selected strong-base ceiling",
    }
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if {k: v for k, v in previous.items() if k != "status"} != {k: v for k, v in config.items() if k != "status"}:
            raise SystemExit("Refusing configuration change after checkpoint")
    else:
        atomic_json(config_path, config)
    atomic_json(run_dir / "manifest.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    checkpoint = completed_checkpoint(run_dir)
    if checkpoint is not None:
        atomic_json(run_dir / "manifest.json", checkpoint)
        print(json.dumps(checkpoint, indent=2, sort_keys=True))
        return

    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(args.threads),
        "MKL_NUM_THREADS": str(args.threads), "OPENBLAS_NUM_THREADS": str(args.threads),
    })
    frame, features, anchor_root = load_dataset(root, args.dataset)
    labels = group_random_split(frame["solvent"].tolist(), args.seed)
    indices = np.arange(len(frame), dtype=int)
    train_idx, valid_idx, test_idx = (indices[labels == split] for split in ("train", "val", "test"))
    target = frame["target"].to_numpy(dtype=np.float64)
    factories = model_factories(args.seed * 1000, args.threads, args.iterations)
    validation_predictions = {}
    for name, factory in factories.items():
        model = factory()
        model.fit(features[train_idx], target[train_idx])
        validation_predictions[name] = np.asarray(model.predict(features[valid_idx]), dtype=np.float64)
    selected, validation_scores = choose_candidate(target[valid_idx], validation_predictions)

    fit_idx = indices[labels != "test"]
    test_predictions = {}
    for name, factory in factories.items():
        model = factory()
        model.fit(features[fit_idx], target[fit_idx])
        test_predictions[name] = np.asarray(model.predict(features[test_idx]), dtype=np.float64)
    selected_prediction = combine(selected, test_predictions)

    if args.dataset == "mnsol":
        anchor_path = anchor_root / f"seed_{args.seed}/predictions.csv"
    else:
        anchor_path = anchor_root / f"compsol_anchor_ood_confirm_seed{args.seed}_v2/predictions.csv"
    anchor_frame = pd.read_csv(anchor_path)
    if not np.array_equal(anchor_frame["row_index"].to_numpy(dtype=int), test_idx):
        raise RuntimeError("anchor prediction rows do not match reconstructed split")
    if not np.allclose(anchor_frame["target"].to_numpy(dtype=float), target[test_idx]):
        raise RuntimeError("anchor targets do not match source labels")
    eligible = anchor_frame["eligible"].astype(bool).to_numpy()
    anchor_prediction = anchor_frame["anchor_prediction"].to_numpy(dtype=np.float64)
    strong_metrics = regression_metrics(target[test_idx][eligible], selected_prediction[eligible])
    anchor_metrics = regression_metrics(target[test_idx][eligible], anchor_prediction[eligible])
    gain = (strong_metrics["rmse"] - anchor_metrics["rmse"]) / strong_metrics["rmse"]
    output = pd.DataFrame({
        "row_index": test_idx, "target": target[test_idx], "eligible": eligible,
        **{name: value for name, value in test_predictions.items()},
        "selected_strong_base": selected_prediction, "anchor_prediction": anchor_prediction,
    })
    prediction_path = run_dir / "predictions.csv"
    atomic_csv(prediction_path, output)
    result = {
        **config, "status": "complete", "rows": int(len(frame)),
        "test_rows": int(len(test_idx)), "eligible_test_rows": int(eligible.sum()),
        "coverage": float(eligible.mean()), "selected_on_validation": selected,
        "validation_rmse_by_candidate": validation_scores,
        "strong_base_metrics_same_rows": strong_metrics,
        "anchor_metrics_same_rows": anchor_metrics,
        "relative_anchor_rmse_improvement": float(gain),
        "large_gain_gate_passed": bool(gain >= 0.1),
        "anchor_prediction_source_sha256": sha256(anchor_path),
        "prediction_sha256": sha256(prediction_path),
    }
    atomic_json(run_dir / "metrics.json", result)
    atomic_json(run_dir / "manifest.json", result)
    marker = run_dir / "injected_failure_seen.txt"
    if args.fault_after_result and not marker.exists():
        marker.write_text(f"prediction_sha256={result['prediction_sha256']}\n", encoding="utf-8")
        raise SystemExit(42)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

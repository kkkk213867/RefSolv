from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_features import (
    SOLUTE_SURFACE,
    SOLVENT_PHYSICS,
    aggregate,
    atomic_csv,
    atomic_json,
    canonical,
    catboost,
    descriptor_features,
    group_random_split,
    molecule_features,
    pair_arrays,
    regression_metrics,
    sha256,
)
from structure_baselines import choose_candidate, combine, model_factories


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "65a4d677fd58efbec00457772dcc9c1e3ec011daf42eae87f1ca219fbdc11467"
K_BUDGETS = (1, 2, 3, 5, None)
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
AGGREGATIONS = ("mean", "median")
FAMILIES = ("anchor_value", "base_residual", "ridge_delta", "extra_trees_delta", "catboost_delta")


def k_name(value: int | None) -> str:
    return "all" if value is None else str(value)


def top_k_pair_mask(
    target_rows: np.ndarray,
    anchor_rows: np.ndarray,
    distance_features: np.ndarray,
    k: int | None,
) -> np.ndarray:
    selected = np.zeros(len(target_rows), dtype=bool)
    for target in np.unique(target_rows):
        positions = np.flatnonzero(target_rows == target)
        if k is None or len(positions) <= k:
            selected[positions] = True
            continue
        anchors = anchor_rows[positions]
        distances = np.linalg.norm(distance_features[anchors] - distance_features[target], axis=1)
        order = np.lexsort((anchors, distances))
        selected[positions[order[:k]]] = True
    return selected


def choose_family_decisions(
    target: np.ndarray,
    base: np.ndarray,
    row_indices: np.ndarray,
    family_predictions: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, object]]:
    decisions: dict[str, dict[str, object]] = {}
    for family, by_aggregation in family_predictions.items():
        best: dict[str, object] | None = None
        for aggregation_name, full_prediction in by_aggregation.items():
            anchored = full_prediction[row_indices]
            eligible = np.isfinite(anchored)
            if not eligible.any():
                continue
            for weight in BLEND_WEIGHTS:
                prediction = (1.0 - weight) * base[eligible] + weight * anchored[eligible]
                score = regression_metrics(target[eligible], prediction)["rmse"]
                candidate = {
                    "aggregation": aggregation_name,
                    "weight": weight,
                    "validation_rmse": score,
                    "eligible_rows": int(eligible.sum()),
                }
                if best is None or score < float(best["validation_rmse"]):
                    best = candidate
        if best is None:
            raise RuntimeError(f"no eligible validation rows for {family}")
        decisions[family] = best
    return decisions


def fit_pair_models(
    pair_features: np.ndarray,
    pair_target: np.ndarray,
    pair_weight: np.ndarray,
    seed: int,
    threads: int,
    iterations: int,
) -> dict[str, object]:
    models: dict[str, object] = {
        "ridge_delta": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "extra_trees_delta": ExtraTreesRegressor(
            n_estimators=300,
            max_features=0.7,
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=threads,
        ),
        "catboost_delta": catboost(seed + 1, threads, iterations, depth=6),
    }
    models["ridge_delta"].fit(pair_features, pair_target, ridge__sample_weight=pair_weight)
    models["extra_trees_delta"].fit(pair_features, pair_target, sample_weight=pair_weight)
    models["catboost_delta"].fit(pair_features, pair_target, sample_weight=pair_weight)
    return models


def family_predictions(
    frame: pd.DataFrame,
    target_y: np.ndarray,
    query_rows: np.ndarray,
    anchor_rows_available: np.ndarray,
    solvent_desc: np.ndarray,
    distance_features: np.ndarray,
    base_full: np.ndarray,
    pair_models: dict[str, object],
    k: int | None,
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    pair_x, pair_targets, pair_anchors, _ = pair_arrays(
        frame, query_rows, anchor_rows_available, solvent_desc
    )
    if not len(pair_targets):
        raise RuntimeError("no query-anchor pairs")
    keep = top_k_pair_mask(pair_targets, pair_anchors, distance_features, k)
    pair_x = pair_x[keep]
    pair_targets = pair_targets[keep]
    pair_anchors = pair_anchors[keep]
    pair_values: dict[str, np.ndarray] = {
        "anchor_value": target_y[pair_anchors],
        "base_residual": base_full[pair_targets] + target_y[pair_anchors] - base_full[pair_anchors],
    }
    for family, model in pair_models.items():
        pair_values[family] = target_y[pair_anchors] + np.asarray(model.predict(pair_x), dtype=np.float64)
    predictions = {
        family: {
            method: aggregate(pair_targets, values, len(frame), method)
            for method in AGGREGATIONS
        }
        for family, values in pair_values.items()
    }
    return predictions, pair_targets


def load_frame(source: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    required = ["SMILES1", "SMILES2", "DeltaGsolv", "type", *SOLVENT_PHYSICS, *SOLUTE_SURFACE]
    frame = pd.read_csv(source, usecols=required)
    frame["solute"] = frame["SMILES1"].map(canonical)
    frame["solvent"] = frame["SMILES2"].map(canonical)
    frame["target"] = pd.to_numeric(frame["DeltaGsolv"], errors="coerce")
    for column in [*SOLVENT_PHYSICS, *SOLUTE_SURFACE]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["solute", "solvent", "target", *SOLVENT_PHYSICS, *SOLUTE_SURFACE]).reset_index(drop=True)
    frame["is_relative"] = frame["type"].astype(str).str.lower().eq("rel").astype(np.float32)
    structure = np.column_stack([
        molecule_features(frame["solute"].tolist(), 512),
        molecule_features(frame["solvent"].tolist(), 128),
        frame[[*SOLVENT_PHYSICS, *SOLUTE_SURFACE, "is_relative"]].to_numpy(dtype=np.float32),
    ]).astype(np.float32)
    distance = np.column_stack([
        frame[SOLVENT_PHYSICS].to_numpy(dtype=np.float64),
        descriptor_features(frame["solvent"].tolist()),
    ])
    return frame, structure, distance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-validation", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 50 <= args.iterations <= 600:
        raise SystemExit("invalid bounded resource request")
    source = root / "data/raw/mnsol.csv"
    if sha256(source) != SOURCE_SHA256:
        raise SystemExit("MNSol source hash mismatch")
    run_dir = root / "runs/fair_anchor_baselines" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "dataset": "MNSol",
        "source_sha256": SOURCE_SHA256,
        "seed": args.seed,
        "threads": args.threads,
        "iterations": args.iterations,
        "device": "cpu",
        "gpu_visible": False,
        "protocol": "unseen-solvent 8:1:1; every conditional method receives identical same-solute anchor labels",
        "anchor_budgets": [k_name(value) for value in K_BUDGETS],
        "families": list(FAMILIES),
        "selection": "base family, aggregation, and blend weight selected on validation only",
        "gate": "catboost_delta beats the best non-catboost anchor-aware competitor by >=10% at two or more anchor budgets",
    }
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if {key: value for key, value in previous.items() if key != "status"} != {key: value for key, value in config.items() if key != "status"}:
            raise SystemExit("Refusing configuration change after checkpoint")
    else:
        atomic_json(config_path, config)
    atomic_json(run_dir / "manifest.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    prediction_path = run_dir / "predictions.csv"
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and prediction_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result.get("prediction_sha256") != sha256(prediction_path):
            raise RuntimeError("completed prediction hash mismatch")
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": str(args.threads),
        "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads),
    })
    frame, structure_x, raw_distance_x = load_frame(source)
    target_y = frame["target"].to_numpy(dtype=np.float64)
    labels = group_random_split(frame["solvent"].tolist(), args.seed)
    indices = np.arange(len(frame), dtype=int)
    train_idx, valid_idx, test_idx = (indices[labels == name] for name in ("train", "val", "test"))
    solvent_desc = descriptor_features(frame["solvent"].tolist())
    validation_path = run_dir / "validation_decisions.json"
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
    else:
        factories = model_factories(args.seed * 1000, args.threads, args.iterations)
        base_models: dict[str, object] = {}
        validation_base_predictions: dict[str, np.ndarray] = {}
        train_base_predictions: dict[str, np.ndarray] = {}
        for name, factory in factories.items():
            model = factory()
            model.fit(structure_x[train_idx], target_y[train_idx])
            base_models[name] = model
            validation_base_predictions[name] = np.asarray(model.predict(structure_x[valid_idx]), dtype=np.float64)
            train_base_predictions[name] = np.asarray(model.predict(structure_x[train_idx]), dtype=np.float64)
        selected_base, base_scores = choose_candidate(target_y[valid_idx], validation_base_predictions)
        base_valid = combine(selected_base, validation_base_predictions)
        base_train = combine(selected_base, train_base_predictions)
        base_full = np.full(len(frame), np.nan, dtype=np.float64)
        base_full[train_idx] = base_train
        base_full[valid_idx] = base_valid
        scaler = StandardScaler().fit(raw_distance_x[train_idx])
        distance_x = scaler.transform(raw_distance_x)
        train_pair_x, train_pair_targets, train_pair_anchors, train_pair_weight = pair_arrays(
            frame, train_idx, train_idx, solvent_desc
        )
        pair_target = target_y[train_pair_targets] - target_y[train_pair_anchors]
        pair_models = fit_pair_models(
            train_pair_x, pair_target, train_pair_weight, args.seed * 1000 + 100, args.threads, args.iterations
        )
        budget_decisions = {}
        for budget in K_BUDGETS:
            predictions, _ = family_predictions(
                frame, target_y, valid_idx, train_idx, solvent_desc, distance_x, base_full, pair_models, budget
            )
            budget_decisions[k_name(budget)] = choose_family_decisions(
                target_y[valid_idx], base_valid, valid_idx, predictions
            )
        validation = {
            "status": "complete",
            "selected_strong_base": selected_base,
            "validation_rmse_by_base_candidate": base_scores,
            "budget_decisions": budget_decisions,
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(valid_idx)),
            "test_rows_sealed": int(len(test_idx)),
        }
        atomic_json(validation_path, validation)
    marker = run_dir / "injected_validation_failure_seen.txt"
    if args.fault_after_validation and not marker.exists():
        marker.write_text(f"validation_sha256={sha256(validation_path)}\n", encoding="utf-8")
        raise SystemExit(42)

    fit_idx = indices[labels != "test"]
    factories = model_factories(args.seed * 1000, args.threads, args.iterations)
    fit_base_predictions: dict[str, np.ndarray] = {}
    test_base_predictions: dict[str, np.ndarray] = {}
    for name, factory in factories.items():
        model = factory()
        model.fit(structure_x[fit_idx], target_y[fit_idx])
        fit_base_predictions[name] = np.asarray(model.predict(structure_x[fit_idx]), dtype=np.float64)
        test_base_predictions[name] = np.asarray(model.predict(structure_x[test_idx]), dtype=np.float64)
    selected_base = str(validation["selected_strong_base"])
    base_fit = combine(selected_base, fit_base_predictions)
    base_test = combine(selected_base, test_base_predictions)
    base_full = np.full(len(frame), np.nan, dtype=np.float64)
    base_full[fit_idx] = base_fit
    base_full[test_idx] = base_test
    scaler = StandardScaler().fit(raw_distance_x[fit_idx])
    distance_x = scaler.transform(raw_distance_x)
    fit_pair_x, fit_pair_targets, fit_pair_anchors, fit_pair_weight = pair_arrays(
        frame, fit_idx, fit_idx, solvent_desc
    )
    pair_models = fit_pair_models(
        fit_pair_x,
        target_y[fit_pair_targets] - target_y[fit_pair_anchors],
        fit_pair_weight,
        args.seed * 1000 + 200,
        args.threads,
        args.iterations,
    )
    output = pd.DataFrame({"row_index": test_idx, "target": target_y[test_idx], "strong_base": base_test})
    results: dict[str, object] = {}
    passed_budgets = 0
    for budget in K_BUDGETS:
        name = k_name(budget)
        predictions, pair_targets = family_predictions(
            frame, target_y, test_idx, fit_idx, solvent_desc, distance_x, base_full, pair_models, budget
        )
        family_metrics: dict[str, object] = {}
        for family in FAMILIES:
            decision = validation["budget_decisions"][name][family]
            anchored = predictions[family][decision["aggregation"]][test_idx]
            eligible = np.isfinite(anchored)
            final = np.full(len(test_idx), np.nan, dtype=np.float64)
            final[eligible] = (1.0 - float(decision["weight"])) * base_test[eligible] + float(decision["weight"]) * anchored[eligible]
            metrics = regression_metrics(target_y[test_idx][eligible], final[eligible])
            family_metrics[family] = {
                "metrics": metrics,
                "coverage": float(eligible.mean()),
                "eligible_rows": int(eligible.sum()),
                "frozen_validation_decision": decision,
            }
            output[f"k_{name}_{family}"] = final
        competitor = min(
            (family for family in FAMILIES if family != "catboost_delta"),
            key=lambda family: family_metrics[family]["metrics"]["rmse"],
        )
        competitor_rmse = float(family_metrics[competitor]["metrics"]["rmse"])
        method_rmse = float(family_metrics["catboost_delta"]["metrics"]["rmse"])
        gain = (competitor_rmse - method_rmse) / competitor_rmse
        passed = gain >= 0.1
        passed_budgets += int(passed)
        results[name] = {
            "pair_count": int(len(pair_targets)),
            "families": family_metrics,
            "best_non_catboost_competitor": competitor,
            "relative_catboost_gain_vs_best_competitor": float(gain),
            "large_gain_gate_passed": bool(passed),
        }
    atomic_csv(prediction_path, output)
    result = {
        **config,
        "status": "complete",
        "selected_strong_base": selected_base,
        "validation_decisions_sha256": sha256(validation_path),
        "test_rows": int(len(test_idx)),
        "results_by_anchor_budget": results,
        "large_gain_budget_count": passed_budgets,
        "overall_gate_passed": bool(passed_budgets >= 2),
        "prediction_sha256": sha256(prediction_path),
    }
    atomic_json(metrics_path, result)
    atomic_json(run_dir / "manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

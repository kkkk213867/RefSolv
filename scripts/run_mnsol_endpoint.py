from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_baselines import load_frame
from core_features import (
    SOURCE_SHA256,
    aggregate,
    atomic_csv,
    atomic_json,
    descriptor_features,
    group_random_split,
    pair_arrays,
    regression_metrics,
    sha256,
)
from structure_baselines import choose_candidate, combine, model_factories


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
METHODS = ("anchordelta", "direct_condition", "solvmate_adapted", "analytic_transport")
AGGREGATIONS = ("mean", "median")
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def tree(seed: int, threads: int, trees: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=trees,
        max_features=0.7,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=threads,
    )


def without_anchor_value(features: np.ndarray) -> np.ndarray:
    # pair_arrays places anchor value immediately before the two relative flags.
    return np.delete(features, features.shape[1] - 3, axis=1)


def choose_decision(
    target: np.ndarray,
    base: np.ndarray,
    rows: np.ndarray,
    candidates: dict[str, np.ndarray],
) -> dict[str, object]:
    best: dict[str, object] | None = None
    for aggregation, full_prediction in candidates.items():
        anchored = full_prediction[rows]
        eligible = np.isfinite(anchored)
        if not eligible.any():
            continue
        for blend in BLEND_WEIGHTS:
            prediction = (1.0 - blend) * base[eligible] + blend * anchored[eligible]
            score = regression_metrics(target[eligible], prediction)["rmse"]
            item = {
                "aggregation": aggregation,
                "blend": blend,
                "validation_rmse": score,
                "eligible_rows": int(eligible.sum()),
            }
            if best is None or score < float(best["validation_rmse"]):
                best = item
    if best is None:
        raise RuntimeError("no eligible rows for validation decision")
    return best


def predict_methods(
    frame: pd.DataFrame,
    target_y: np.ndarray,
    query_rows: np.ndarray,
    anchor_rows: np.ndarray,
    solvent_desc: np.ndarray,
    base_full: np.ndarray,
    models: dict[str, ExtraTreesRegressor],
) -> dict[str, dict[str, np.ndarray]]:
    pair_x, pair_targets, pair_anchors, _ = pair_arrays(
        frame, query_rows, anchor_rows, solvent_desc
    )
    if not len(pair_targets):
        raise RuntimeError("no query-anchor pairs")
    pair_values = {
        "anchordelta": target_y[pair_anchors]
        + models["anchordelta"].predict(pair_x),
        "direct_condition": models["direct_condition"].predict(pair_x),
        "solvmate_adapted": target_y[pair_anchors]
        + models["solvmate_adapted"].predict(without_anchor_value(pair_x)),
        "analytic_transport": base_full[pair_targets]
        + target_y[pair_anchors]
        - base_full[pair_anchors],
    }
    return {
        method: {
            aggregation: aggregate(pair_targets, values, len(frame), aggregation)
            for aggregation in AGGREGATIONS
        }
        for method, values in pair_values.items()
    }


def fit_models(
    pair_x: np.ndarray,
    pair_targets: np.ndarray,
    pair_anchors: np.ndarray,
    pair_weight: np.ndarray,
    target_y: np.ndarray,
    seed: int,
    threads: int,
    trees: int,
) -> dict[str, ExtraTreesRegressor]:
    models = {
        "anchordelta": tree(seed, threads, trees),
        "direct_condition": tree(seed + 1, threads, trees),
        "solvmate_adapted": tree(seed + 2, threads, trees),
    }
    models["anchordelta"].fit(
        pair_x,
        target_y[pair_targets] - target_y[pair_anchors],
        sample_weight=pair_weight,
    )
    models["direct_condition"].fit(
        pair_x, target_y[pair_targets], sample_weight=pair_weight
    )
    models["solvmate_adapted"].fit(
        without_anchor_value(pair_x),
        target_y[pair_targets] - target_y[pair_anchors],
        sample_weight=pair_weight,
    )
    return models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-validation", action="store_true")
    parser.add_argument("--endpoint", choices=("absolute",), default="absolute")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if args.seed not in {47, 71, 97, 113, 131}:
        raise SystemExit("seed outside frozen confirmation set")
    if not 1 <= args.threads <= 16 or not 50 <= args.trees <= 500:
        raise SystemExit("invalid bounded resource request")
    affinity_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if not args.audit_only and (affinity_count is None or affinity_count > 16):
        raise SystemExit(f"CPU affinity is not safely bounded: {affinity_count}")
    source = root / "data/raw/mnsol.csv"
    if sha256(source) != SOURCE_SHA256:
        raise RuntimeError("MNSol source hash mismatch")
    run_dir = root / "runs/endpoint_matched_mnsol" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "dataset": "MNSol",
        "source_sha256": SOURCE_SHA256,
        "seed": args.seed,
        "threads": args.threads,
        "trees": args.trees,
        "iterations": args.iterations,
        "cpu_affinity_count": affinity_count,
        "device": "cpu",
        "gpu_visible": False,
        "methods": list(METHODS),
        "endpoint": args.endpoint,
        "protocol": "original outer solvent-group 8:1:1; absolute query/reference/fitting/validation rows only; identical pairs/features/model budget",
        "solvmate_label": "task adaptation to free-energy regression, not reproduction of the original solubility ranking metric",
    }
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        comparable = lambda x: {k: v for k, v in x.items() if k != "status"}
        if comparable(previous) != comparable(config):
            raise RuntimeError("configuration changed after checkpoint")
    else:
        atomic_json(config_path, config)
    atomic_json(run_dir / "manifest.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    prediction_path = run_dir / "predictions.csv"
    metrics_path = run_dir / "metrics.json"
    if prediction_path.exists() and metrics_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result["prediction_sha256"] != sha256(prediction_path):
            raise RuntimeError("completed prediction hash mismatch")
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(args.threads),
            "MKL_NUM_THREADS": str(args.threads),
            "OPENBLAS_NUM_THREADS": str(args.threads),
        }
    )
    frame, structure_x, _ = load_frame(source)
    target_y = frame["target"].to_numpy(dtype=np.float64)
    labels = group_random_split(frame["solvent"].tolist(), args.seed)
    indices = np.arange(len(frame), dtype=int)
    allowed = frame["is_relative"].to_numpy(dtype=int) == 0
    train_idx, valid_idx, test_idx = (
        indices[(labels == split) & allowed] for split in ("train", "val", "test")
    )
    if not all(len(rows) for rows in (train_idx, valid_idx, test_idx)):
        raise RuntimeError("insufficient endpoint-specific data in split")
    solvent_desc = descriptor_features(frame["solvent"].tolist())
    validation_path = run_dir / "validation_decisions.json"
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
    else:
        factories = model_factories(args.seed * 1000, args.threads, args.iterations)
        base_models = {}
        train_base_predictions = {}
        valid_base_predictions = {}
        for name, factory in factories.items():
            model = factory()
            model.fit(structure_x[train_idx], target_y[train_idx])
            base_models[name] = model
            train_base_predictions[name] = model.predict(structure_x[train_idx])
            valid_base_predictions[name] = model.predict(structure_x[valid_idx])
        selected_base, base_scores = choose_candidate(
            target_y[valid_idx], valid_base_predictions
        )
        base_full = np.full(len(frame), np.nan, dtype=np.float64)
        base_full[train_idx] = combine(selected_base, train_base_predictions)
        base_valid = combine(selected_base, valid_base_predictions)
        base_full[valid_idx] = base_valid
        pair_x, pair_targets, pair_anchors, pair_weight = pair_arrays(
            frame, train_idx, train_idx, solvent_desc
        )
        models = fit_models(
            pair_x,
            pair_targets,
            pair_anchors,
            pair_weight,
            target_y,
            args.seed * 1000 + 400,
            args.threads,
            args.trees,
        )
        predictions = predict_methods(
            frame,
            target_y,
            valid_idx,
            train_idx,
            solvent_desc,
            base_full,
            models,
        )
        decisions = {
            method: choose_decision(
                target_y[valid_idx], base_valid, valid_idx, predictions[method]
            )
            for method in METHODS
        }
        validation = {
            "status": "complete",
            "selected_strong_base": selected_base,
            "validation_rmse_by_base_candidate": base_scores,
            "decisions": decisions,
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(valid_idx)),
            "test_rows_sealed": int(len(test_idx)),
        }
        atomic_json(validation_path, validation)
    marker = run_dir / "injected_validation_failure_seen.txt"
    if args.fault_after_validation and not marker.exists():
        marker.write_text(sha256(validation_path) + "\n", encoding="utf-8")
        raise SystemExit(42)

    fit_idx = indices[(labels != "test") & allowed]
    factories = model_factories(args.seed * 1000, args.threads, args.iterations)
    fit_base_predictions = {}
    test_base_predictions = {}
    for name, factory in factories.items():
        model = factory()
        model.fit(structure_x[fit_idx], target_y[fit_idx])
        fit_base_predictions[name] = model.predict(structure_x[fit_idx])
        test_base_predictions[name] = model.predict(structure_x[test_idx])
    selected_base = str(validation["selected_strong_base"])
    base_fit = combine(selected_base, fit_base_predictions)
    base_test = combine(selected_base, test_base_predictions)
    base_full = np.full(len(frame), np.nan, dtype=np.float64)
    base_full[fit_idx] = base_fit
    base_full[test_idx] = base_test
    pair_x, pair_targets, pair_anchors, pair_weight = pair_arrays(
        frame, fit_idx, fit_idx, solvent_desc
    )
    models = fit_models(
        pair_x,
        pair_targets,
        pair_anchors,
        pair_weight,
        target_y,
        args.seed * 1000 + 800,
        args.threads,
        args.trees,
    )
    predictions = predict_methods(
        frame, target_y, test_idx, fit_idx, solvent_desc, base_full, models
    )
    output = pd.DataFrame(
        {
            "row_index": test_idx,
            "solute": frame.loc[test_idx, "solute"].to_numpy(),
            "solvent": frame.loc[test_idx, "solvent"].to_numpy(),
            "target": target_y[test_idx],
            "strong_base": base_test,
        }
    )
    method_results = {}
    for method in METHODS:
        decision = validation["decisions"][method]
        anchored = predictions[method][decision["aggregation"]][test_idx]
        eligible = np.isfinite(anchored)
        final = base_test.copy()
        blend = float(decision["blend"])
        final[eligible] = (1.0 - blend) * base_test[eligible] + blend * anchored[eligible]
        output[f"{method}_eligible"] = eligible
        output[method] = final
        method_results[method] = {
            "full_test_metrics_with_base_fallback": regression_metrics(target_y[test_idx], final),
            "eligible_metrics": regression_metrics(target_y[test_idx][eligible], final[eligible]),
            "eligible_base_metrics": regression_metrics(target_y[test_idx][eligible], base_test[eligible]),
            "coverage": float(eligible.mean()),
            "eligible_rows": int(eligible.sum()),
            "frozen_validation_decision": decision,
        }
    atomic_csv(prediction_path, output)
    direct_rmse = method_results["direct_condition"]["eligible_metrics"]["rmse"]
    delta_rmse = method_results["anchordelta"]["eligible_metrics"]["rmse"]
    result = {
        **config,
        "status": "complete",
        "selected_strong_base": selected_base,
        "validation_decisions_sha256": sha256(validation_path),
        "test_rows": int(len(test_idx)),
        "endpoint_assertion": bool(allowed[train_idx].all() and allowed[valid_idx].all() and allowed[fit_idx].all() and allowed[test_idx].all()),
        "methods": method_results,
        "anchordelta_relative_gain_vs_direct_condition": float(
            (direct_rmse - delta_rmse) / direct_rmse
        ),
        "anchordelta_beats_direct_condition": bool(delta_rmse < direct_rmse),
        "prediction_sha256": sha256(prediction_path),
    }
    atomic_json(metrics_path, result)
    atomic_json(run_dir / "manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

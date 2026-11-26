from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_features import (  # noqa: E402
    aggregate,
    atomic_csv,
    atomic_json,
    canonical,
    catboost,
    group_random_split,
    molecule_features,
    regression_metrics,
)


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK_SHA256 = "a68bb5ba4f120846f8250cb79f18afd6439cebba4e7d418f2e54ba38919d91b7"
WEIGHTS = (0.25, 0.5, 0.75, 1.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pair_arrays(
    frame: pd.DataFrame,
    targets: np.ndarray,
    anchors: np.ndarray,
    solute_desc: np.ndarray,
    solvent_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    anchor_by_solute: dict[str, list[int]] = {}
    for index in anchors:
        anchor_by_solute.setdefault(frame.at[index, "solute"], []).append(int(index))
    target_rows: list[int] = []
    anchor_rows: list[int] = []
    weights: list[float] = []
    for target_index in targets:
        candidates = [index for index in anchor_by_solute.get(frame.at[target_index, "solute"], []) if index != target_index]
        if not candidates:
            continue
        for anchor_index in candidates:
            target_rows.append(int(target_index))
            anchor_rows.append(anchor_index)
            weights.append(1.0 / len(candidates))
    target_array = np.asarray(target_rows, dtype=int)
    anchor_array = np.asarray(anchor_rows, dtype=int)
    if not len(target_array):
        return np.empty((0, 0)), target_array, anchor_array, np.empty(0)
    labels = frame["target"].to_numpy(dtype=np.float32)
    features = np.column_stack([
        solute_desc[target_array], solvent_features[target_array], solvent_features[anchor_array],
        solvent_features[target_array] - solvent_features[anchor_array], labels[anchor_array],
    ]).astype(np.float32)
    return features, target_array, anchor_array, np.asarray(weights, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="compsol_anchor_ood_smoke_v1")
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--prepare-cache-only", action="store_true")
    parser.add_argument("--fault-after-result", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 50 <= args.iterations <= 1000:
        raise SystemExit("invalid bounded CPU request")
    workbook = root / "data/raw/CombiSolv-Exp.xlsx"
    if sha256(workbook) != WORKBOOK_SHA256:
        raise SystemExit("missing or hash-mismatched workbook")
    run_dir = root / "runs/ood" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running", "seed": args.seed,
        "threads": args.threads, "iterations": args.iterations, "device": "cpu", "gpu_visible": False,
        "workbook_sha256": WORKBOOK_SHA256, "source_filter": "Source_all contains CompSol",
        "protocol": "outer unseen-solvent 8:1:1; MNSol-locked CatBoost delta route; validation-only aggregation/weight",
        "gate": "anchor RMSE >=10% below base on same eligible rows, coverage >=70%",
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

    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads), "OPENBLAS_NUM_THREADS": str(args.threads)})
    cache_dir = root / "runs/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "compsol_source_cache.csv"
    cache_manifest_path = cache_dir / "compsol_source_cache.json"
    if cache_path.exists() and cache_manifest_path.exists():
        cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
        if cache_manifest.get("workbook_sha256") != WORKBOOK_SHA256 or cache_manifest.get("cache_sha256") != sha256(cache_path):
            raise RuntimeError("CompSol cache provenance mismatch")
        frame = pd.read_csv(cache_path)
    else:
        frame = pd.read_excel(
            workbook, sheet_name="data",
            usecols=["smiles_solvent", "smiles_solute", "dGsolv_avg [kcal/mol]", "Source_all"],
            engine="openpyxl",
        )
        frame = frame.loc[frame["Source_all"].astype(str).str.contains("CompSol", case=False, regex=False)].copy()
        frame["solute"] = frame["smiles_solute"].map(canonical)
        frame["solvent"] = frame["smiles_solvent"].map(canonical)
        frame["target"] = pd.to_numeric(frame["dGsolv_avg [kcal/mol]"], errors="coerce")
        frame = frame.dropna(subset=["solute", "solvent", "target"]).reset_index(drop=True)
        frame = frame[["solute", "solvent", "target"]]
        atomic_csv(cache_path, frame)
        atomic_json(cache_manifest_path, {"workbook_sha256": WORKBOOK_SHA256, "cache_sha256": sha256(cache_path), "rows": int(len(frame))})
    if not 3400 <= len(frame) <= 3600:
        raise RuntimeError(f"unexpected CompSol row count: {len(frame)}")
    if args.prepare_cache_only:
        print(json.dumps({"status": "cache_complete", "rows": len(frame), "cache_sha256": sha256(cache_path)}, indent=2))
        return
    labels = group_random_split(frame["solvent"].tolist(), args.seed)
    all_indices = np.arange(len(frame), dtype=int)
    train_idx, valid_idx, test_idx = (all_indices[labels == name] for name in ("train", "val", "test"))
    solute_features = molecule_features(frame["solute"].tolist(), 512)
    solvent_features = molecule_features(frame["solvent"].tolist(), 128)
    solute_desc = solute_features[:, -10:]
    base_x = np.column_stack([solute_features, solvent_features]).astype(np.float32)
    target_y = frame["target"].to_numpy(dtype=np.float64)

    base_train = catboost(args.seed * 100, args.threads, args.iterations)
    base_train.fit(base_x[train_idx], target_y[train_idx])
    valid_base = base_train.predict(base_x[valid_idx]).astype(np.float64)
    train_x, train_targets, train_anchors, train_weights = pair_arrays(frame, train_idx, train_idx, solute_desc, solvent_features)
    valid_x, valid_targets, valid_anchors, _ = pair_arrays(frame, valid_idx, train_idx, solute_desc, solvent_features)
    delta_model = catboost(args.seed * 100 + 1, args.threads, args.iterations, depth=6)
    delta_model.fit(train_x, target_y[train_targets] - target_y[train_anchors], sample_weight=train_weights)
    valid_pair = target_y[valid_anchors] + delta_model.predict(valid_x)
    candidates = {"base_only": ("mean", 0.0, regression_metrics(target_y[valid_idx], valid_base)["rmse"])}
    for method in ("mean", "median"):
        anchored = aggregate(valid_targets, valid_pair, len(frame), method)
        eligible = np.isfinite(anchored[valid_idx])
        for weight in WEIGHTS:
            prediction = (1.0 - weight) * valid_base[eligible] + weight * anchored[valid_idx][eligible]
            candidates[f"{method}_{weight:.2f}"] = (method, weight, regression_metrics(target_y[valid_idx][eligible], prediction)["rmse"])
    selected = min(candidates, key=lambda name: candidates[name][2])
    selected_method, selected_weight, selected_val_rmse = candidates[selected]

    fit_idx = all_indices[labels != "test"]
    base_final = catboost(args.seed * 100 + 2, args.threads, args.iterations)
    base_final.fit(base_x[fit_idx], target_y[fit_idx])
    test_base = base_final.predict(base_x[test_idx]).astype(np.float64)
    fit_x, fit_targets, fit_anchors, fit_weights = pair_arrays(frame, fit_idx, fit_idx, solute_desc, solvent_features)
    test_x, test_targets, test_anchors, _ = pair_arrays(frame, test_idx, fit_idx, solute_desc, solvent_features)
    delta_final = catboost(args.seed * 100 + 3, args.threads, args.iterations, depth=6)
    delta_final.fit(fit_x, target_y[fit_targets] - target_y[fit_anchors], sample_weight=fit_weights)
    anchored_test = aggregate(test_targets, target_y[test_anchors] + delta_final.predict(test_x), len(frame), selected_method)
    eligible = np.isfinite(anchored_test[test_idx])
    final_prediction = test_base.copy()
    final_prediction[eligible] = (1.0 - selected_weight) * test_base[eligible] + selected_weight * anchored_test[test_idx][eligible]
    base_metric = regression_metrics(target_y[test_idx][eligible], test_base[eligible])
    anchor_metric = regression_metrics(target_y[test_idx][eligible], final_prediction[eligible])
    improvement = (base_metric["rmse"] - anchor_metric["rmse"]) / base_metric["rmse"]
    predictions = pd.DataFrame({"row_index": test_idx, "target": target_y[test_idx], "eligible": eligible, "base_prediction": test_base, "anchor_prediction": final_prediction})
    prediction_path = run_dir / "predictions.csv"
    atomic_csv(prediction_path, predictions)
    result = {**config, "status": "complete", "rows": int(len(frame)), "unique_solvents": int(frame["solvent"].nunique()),
              "test_rows": int(len(test_idx)), "eligible_test_rows": int(eligible.sum()), "coverage": float(eligible.mean()),
              "selected_on_validation": selected, "selected_validation_rmse": selected_val_rmse,
              "base_metrics_same_rows": base_metric, "anchor_metrics_same_rows": anchor_metric,
              "relative_rmse_improvement": float(improvement),
              "large_gain_gate_passed": bool(eligible.mean() >= 0.7 and improvement >= 0.1),
              "prediction_sha256": sha256(prediction_path)}
    atomic_json(run_dir / "metrics.json", result)
    atomic_json(run_dir / "manifest.json", result)
    marker = run_dir / "injected_failure_seen.txt"
    if args.fault_after_result and not marker.exists():
        marker.write_text(f"prediction_sha256={result['prediction_sha256']}\n", encoding="utf-8")
        raise SystemExit(42)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

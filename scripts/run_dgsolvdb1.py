from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dgsolvdb1_data import (
    COMMIT,
    DATA_RELATIVE,
    DATA_SHA256,
    EXCLUDED_SOURCE_PATTERN,
    EXPECTED_ROOT,
    STRUCTURE_COLUMNS,
)
from core_features import (
    SOURCE_SHA256,
    atomic_csv,
    atomic_json,
    canonical,
    molecule_features,
    regression_metrics,
    sha256,
)


TREES = 500
THREADS = 8
BLEND = 0.75
SOLUTE_BITS = 512
SOLVENT_BITS = 128
EXTERNAL_TARGET = "dGsolv_avg [kcal/mol]"


def feature_map(values: pd.Series, bits: int) -> dict[str, np.ndarray]:
    unique = sorted(set(values))
    matrix = molecule_features(unique, bits)
    return {value: matrix[index] for index, value in enumerate(unique)}


def stack(mapping: dict[str, np.ndarray], values: pd.Series) -> np.ndarray:
    return np.stack([mapping[value] for value in values], axis=0)


def independent_structure(frame: pd.DataFrame, mnsol_pairs: set[tuple[str, str]]) -> pd.DataFrame:
    output = frame.loc[
        ~frame["Source_all"].astype(str).str.contains(EXCLUDED_SOURCE_PATTERN, case=False, regex=True)
    ].copy()
    output["solute"] = output["Solute SMILES"].map(canonical)
    output["solvent"] = output["Solvent SMILES"].map(canonical)
    output = output.dropna(subset=["solute", "solvent"])
    pairs = pd.Series(list(zip(output["solute"], output["solvent"])), index=output.index)
    output = output.loc[~pairs.isin(mnsol_pairs)].copy()
    output["source_index"] = output.index
    return output.drop_duplicates(["solute", "solvent"]).reset_index(drop=True)


def ordered_pairs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets: list[int] = []
    anchors: list[int] = []
    weights: list[float] = []
    for _, group in frame.groupby("solute", sort=True):
        rows = group.index.to_numpy(dtype=int)
        if len(rows) < 2:
            continue
        for target in rows:
            other = rows[rows != target]
            targets.extend([int(target)] * len(other))
            anchors.extend(other.tolist())
            weights.extend([1.0 / len(other)] * len(other))
    return np.asarray(targets, dtype=int), np.asarray(anchors, dtype=int), np.asarray(weights, dtype=float)


def delta_features(
    solute: np.ndarray,
    solvent: np.ndarray,
    labels: np.ndarray,
    targets: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        [
            solute[targets],
            solvent[targets],
            solvent[anchors],
            solvent[targets] - solvent[anchors],
            labels[anchors],
        ]
    ).astype(np.float32)


def aggregate(rows: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    result = np.full(size, np.nan, dtype=float)
    for row in np.unique(rows):
        result[row] = float(np.mean(values[rows == row]))
    return result


def bootstrap_improvement(target: np.ndarray, base: np.ndarray, assisted: np.ndarray, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed + 910_000)
    n = len(target)
    values = np.empty(5000, dtype=float)
    for index in range(len(values)):
        sample = rng.integers(0, n, size=n)
        base_rmse = np.sqrt(np.mean((base[sample] - target[sample]) ** 2))
        assisted_rmse = np.sqrt(np.mean((assisted[sample] - target[sample]) ** 2))
        values[index] = base_rmse - assisted_rmse
    return {
        "absolute_rmse_improvement_p2_5": float(np.quantile(values, 0.025)),
        "absolute_rmse_improvement_p50": float(np.quantile(values, 0.5)),
        "absolute_rmse_improvement_p97_5": float(np.quantile(values, 0.975)),
        "probability_positive": float(np.mean(values > 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen MNSol-to-dGsolvDB1 zero-tune transfer.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-fit", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.root.resolve()
    if root != EXPECTED_ROOT:
        raise ValueError("unexpected root")
    if args.seed not in {11, 22, 33, 44, 55}:
        raise ValueError("seed outside frozen set")
    external_path = root / DATA_RELATIVE
    mnsol_path = root / "data/raw/mnsol.csv"
    if sha256(external_path) != DATA_SHA256 or sha256(mnsol_path) != SOURCE_SHA256:
        raise RuntimeError("locked input changed")
    run = root / "runs/external_transfer/dgsolvdb1_zero_tune" / args.run_tag
    config = {
        "dataset_commit": COMMIT,
        "dataset_sha256": DATA_SHA256,
        "mnsol_sha256": SOURCE_SHA256,
        "seed": args.seed,
        "trees": TREES,
        "threads": THREADS,
        "blend": BLEND,
        "aggregation": "mean_all_anchors",
        "excluded_source_pattern": EXCLUDED_SOURCE_PATTERN,
        "external_label_selection": False,
        "external_target_loaded_before_fit": False,
        "device": "cpu",
        "gpu_visible": False,
    }
    config_path = run / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("configuration changed")
    atomic_json(config_path, config)
    if args.audit_only:
        print(json.dumps({"status": "AUDIT_PASS", **config}, indent=2, sort_keys=True))
        return
    metrics_path = run / "metrics.json"
    predictions_path = run / "predictions.csv"
    if metrics_path.is_file() and predictions_path.is_file():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result["prediction_sha256"] != sha256(predictions_path):
            raise RuntimeError("completed prediction hash mismatch")
        print(metrics_path.read_text(encoding="utf-8"))
        return

    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(THREADS),
            "MKL_NUM_THREADS": str(THREADS),
            "OPENBLAS_NUM_THREADS": str(THREADS),
        }
    )
    mnsol = pd.read_csv(mnsol_path, usecols=["SMILES1", "SMILES2", "DeltaGsolv"])
    mnsol["solute"] = mnsol["SMILES1"].map(canonical)
    mnsol["solvent"] = mnsol["SMILES2"].map(canonical)
    mnsol["target"] = pd.to_numeric(mnsol["DeltaGsolv"], errors="coerce")
    mnsol = mnsol.dropna(subset=["solute", "solvent", "target"]).drop_duplicates(["solute", "solvent"]).reset_index(drop=True)
    mnsol_pairs = set(zip(mnsol["solute"], mnsol["solvent"]))
    external_structure = pd.read_csv(external_path, usecols=STRUCTURE_COLUMNS)
    external = independent_structure(external_structure, mnsol_pairs)

    checkpoint_path = run / "models.joblib"
    if not checkpoint_path.is_file():
        solute_map = feature_map(pd.concat([mnsol["solute"], external["solute"]]), SOLUTE_BITS)
        solvent_map = feature_map(pd.concat([mnsol["solvent"], external["solvent"]]), SOLVENT_BITS)
        mn_solute = stack(solute_map, mnsol["solute"])
        mn_solvent = stack(solvent_map, mnsol["solvent"])
        labels = mnsol["target"].to_numpy(dtype=float)
        direct_x = np.column_stack([mn_solute, mn_solvent]).astype(np.float32)
        direct = ExtraTreesRegressor(n_estimators=TREES, max_features=0.7, min_samples_leaf=1, random_state=args.seed, n_jobs=THREADS)
        direct.fit(direct_x, labels)
        pair_target, pair_anchor, pair_weight = ordered_pairs(mnsol)
        pair_x = delta_features(mn_solute, mn_solvent, labels, pair_target, pair_anchor)
        delta = ExtraTreesRegressor(n_estimators=TREES, max_features=0.7, min_samples_leaf=1, random_state=args.seed + 1000, n_jobs=THREADS)
        delta.fit(pair_x, labels[pair_target] - labels[pair_anchor], sample_weight=pair_weight)
        payload = {
            "direct": direct,
            "delta": delta,
            "solute_map": solute_map,
            "solvent_map": solvent_map,
            "mnsol_pair_count": int(len(pair_target)),
            "external_target_loaded": False,
            "config": config,
        }
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_suffix(".tmp")
        joblib.dump(payload, temporary)
        os.replace(temporary, checkpoint_path)
    payload = joblib.load(checkpoint_path)
    if payload["config"] != config or payload["external_target_loaded"] is not False:
        raise RuntimeError("invalid checkpoint provenance")
    if args.fault_after_fit and not (run / "fault_after_fit.json").is_file():
        atomic_json(run / "fault_after_fit.json", {"exit_code": 42, "checkpoint_sha256": sha256(checkpoint_path), "external_target_loaded": False})
        raise SystemExit(42)

    # This is the first point at which the external target column is read.
    external_target = pd.read_csv(external_path, usecols=[EXTERNAL_TARGET])[EXTERNAL_TARGET]
    external["target"] = pd.to_numeric(external["source_index"].map(external_target), errors="coerce")
    external = external.dropna(subset=["target"]).reset_index(drop=True)
    solute_matrix = stack(payload["solute_map"], external["solute"])
    solvent_matrix = stack(payload["solvent_map"], external["solvent"])
    labels = external["target"].to_numpy(dtype=float)
    direct_x = np.column_stack([solute_matrix, solvent_matrix]).astype(np.float32)
    base = np.asarray(payload["direct"].predict(direct_x), dtype=float)
    pair_target, pair_anchor, _ = ordered_pairs(external)
    pair_x = delta_features(solute_matrix, solvent_matrix, labels, pair_target, pair_anchor)
    reconstructed = labels[pair_anchor] + np.asarray(payload["delta"].predict(pair_x), dtype=float)
    delta_prediction = aggregate(pair_target, reconstructed, len(external))
    raw_anchor = aggregate(pair_target, labels[pair_anchor], len(external))
    base_residual = aggregate(pair_target, base[pair_target] + labels[pair_anchor] - base[pair_anchor], len(external))
    eligible = np.isfinite(delta_prediction)
    assisted = base.copy()
    assisted[eligible] = base[eligible] + BLEND * (delta_prediction[eligible] - base[eligible])
    metrics = {
        "direct_base": regression_metrics(labels[eligible], base[eligible]),
        "raw_anchor": regression_metrics(labels[eligible], raw_anchor[eligible]),
        "base_residual": regression_metrics(labels[eligible], base_residual[eligible]),
        "direct_delta": regression_metrics(labels[eligible], assisted[eligible]),
    }
    gain = 1.0 - metrics["direct_delta"]["rmse"] / metrics["direct_base"]["rmse"]
    output = pd.DataFrame(
        {
            "source_index": external["source_index"],
            "solute": external["solute"],
            "solvent": external["solvent"],
            "target": labels,
            "eligible": eligible,
            "direct_base": base,
            "raw_anchor": raw_anchor,
            "base_residual": base_residual,
            "direct_delta": assisted,
        }
    )
    atomic_csv(predictions_path, output)
    result = {
        **config,
        "status": "COMPLETE",
        "checkpoint_sha256": sha256(checkpoint_path),
        "mnsol_pair_count": int(payload["mnsol_pair_count"]),
        "external_rows": int(len(external)),
        "eligible_rows": int(eligible.sum()),
        "coverage": float(eligible.mean()),
        "metrics_same_rows": metrics,
        "relative_rmse_improvement": float(gain),
        "bootstrap": bootstrap_improvement(labels[eligible], base[eligible], assisted[eligible], args.seed),
        "promotion_gate": bool(gain >= 0.10 and metrics["direct_delta"]["mae"] <= metrics["direct_base"]["mae"] and eligible.sum() >= 1000 and eligible.mean() >= 0.70),
        "prediction_sha256": sha256(predictions_path),
    }
    atomic_json(metrics_path, result)
    print(metrics_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

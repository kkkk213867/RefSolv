from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "65a4d677fd58efbec00457772dcc9c1e3ec011daf42eae87f1ca219fbdc11467"
SOLVENT_PHYSICS = ["eps", "n", "alpha", "beta", "gamma", "phi**2", "psi**2", "beta**2"]
SOLUTE_SURFACE = [
    "H", "C", "HC", "CC", "CC2", "N", "HN", "HN2", "CN", "NC", "NC2", "NC3",
    "O", "HO", "HO2", "OC", "CO2", "ON", "OO", "F", "Cl", "Br", "I", "FC",
    "ClC", "BrC", "IC", "Si", "OSi", "P", "HP", "OP", "S", "HS", "OS", "SP",
    "SS", "TotalArea",
]
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
NAMED_SOLVENT_SMILES = {
    "benzene": "c1ccccc1",
    "hexane": "CCCCCC",
    "octanol": "CCCCCCCCO",
    "water": "O",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def canonical(value: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(value))
    return None if molecule is None else Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)


def group_random_split(groups: list[str], seed: int) -> np.ndarray:
    unique = np.array(sorted(set(groups)), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    train_end = int(np.floor(0.8 * len(unique)))
    valid_end = train_end + max(1, int(np.floor(0.1 * len(unique))))
    mapping = {value: "train" for value in unique[:train_end]}
    mapping.update({value: "val" for value in unique[train_end:valid_end]})
    mapping.update({value: "test" for value in unique[valid_end:]})
    return np.array([mapping[value] for value in groups], dtype=object)


def named_solvent_split(groups: list[str], test_group: str, seed: int) -> np.ndarray:
    unique = np.array(sorted(set(groups) - {test_group}), dtype=object)
    if test_group not in set(groups) or len(unique) < 10:
        raise ValueError("missing named test solvent or too few remaining solvent groups")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    validation_count = max(1, int(np.floor(0.1 * len(unique))))
    validation_groups = set(unique[:validation_count])
    return np.array([
        "test" if value == test_group else ("val" if value in validation_groups else "train")
        for value in groups
    ], dtype=object)


def molecule_features(smiles: list[str], bits: int) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    output = np.empty((len(smiles), bits + 10), dtype=np.float32)
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(value)
        output[index, :bits] = generator.GetFingerprintAsNumPy(molecule)
        output[index, bits:] = [
            Descriptors.MolWt(molecule), Crippen.MolLogP(molecule), rdMolDescriptors.CalcTPSA(molecule),
            Lipinski.NumHDonors(molecule), Lipinski.NumHAcceptors(molecule), Lipinski.NumRotatableBonds(molecule),
            rdMolDescriptors.CalcFractionCSP3(molecule), rdMolDescriptors.CalcNumRings(molecule),
            molecule.GetNumHeavyAtoms(), rdMolDescriptors.CalcNumAromaticRings(molecule),
        ]
    return output


def descriptor_features(smiles: list[str]) -> np.ndarray:
    return molecule_features(smiles, 1)[:, 1:]


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - target
    return {
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
    }


def catboost(seed: int, threads: int, iterations: int, depth: int = 7):
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=iterations, depth=depth, learning_rate=0.035, l2_leaf_reg=10.0,
        random_strength=0.3, loss_function="RMSE", random_seed=seed,
        thread_count=threads, verbose=False, allow_writing_files=False,
    )


def pair_arrays(
    frame: pd.DataFrame,
    targets: np.ndarray,
    anchors: np.ndarray,
    solvent_desc: np.ndarray,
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
    physics = frame[SOLVENT_PHYSICS].to_numpy(dtype=np.float32)
    surface = frame[SOLUTE_SURFACE].to_numpy(dtype=np.float32)
    relative = frame["is_relative"].to_numpy(dtype=np.float32)
    labels = frame["target"].to_numpy(dtype=np.float32)
    features = np.column_stack([
        surface[target_array], physics[target_array], physics[anchor_array],
        physics[target_array] - physics[anchor_array], solvent_desc[target_array],
        solvent_desc[anchor_array], labels[anchor_array], relative[target_array], relative[anchor_array],
    ]).astype(np.float32)
    return features, target_array, anchor_array, np.asarray(weights, dtype=np.float64)


def aggregate(target_rows: np.ndarray, values: np.ndarray, row_count: int, method: str) -> np.ndarray:
    output = np.full(row_count, np.nan, dtype=np.float64)
    for index in np.unique(target_rows):
        selected = values[target_rows == index]
        output[index] = float(np.median(selected) if method == "median" else np.mean(selected))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="mnsol_anchor_ood_smoke_v1")
    parser.add_argument("--seeds", default="29")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--test-solvent-name", choices=sorted(NAMED_SOLVENT_SMILES))
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-seeds", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    seeds = [int(value) for value in args.seeds.split(",") if value]
    if not seeds or len(seeds) > 5 or len(set(seeds)) != len(seeds):
        raise SystemExit("provide one to five distinct seeds")
    if not 1 <= args.threads <= 16 or not 50 <= args.iterations <= 1000:
        raise SystemExit("invalid bounded CPU request")
    source = root / "data/raw/mnsol.csv"
    if not source.is_file() or sha256(source) != SOURCE_SHA256:
        raise SystemExit("missing or hash-mismatched MNSol source")
    run_dir = root / "runs/ood" / args.run_tag
    protocol = (
        f"named solvent holdout ({args.test_solvent_name}); validation solvents sampled only from non-test solvents; anchor labels from non-test solvents only"
        if args.test_solvent_name else
        "outer unseen-solvent 8:1:1; validation-only selection; anchor labels from non-test solvents only"
    )
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "source_sha256": SOURCE_SHA256,
        "protocol": protocol,
        "seeds": seeds, "threads": args.threads, "iterations": args.iterations,
        "device": "cpu", "gpu_visible": False,
        "gate": "anchor RMSE >=10% below base on the same eligible test rows, coverage >=70%",
    }
    if args.test_solvent_name:
        config["test_solvent_name"] = args.test_solvent_name
        config["test_solvent_canonical_smiles"] = canonical(NAMED_SOLVENT_SMILES[args.test_solvent_name])
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if {k: v for k, v in previous.items() if k != "status"} != {k: v for k, v in config.items() if k != "status"}:
            raise SystemExit("Refusing configuration change after checkpoints exist")
    else:
        atomic_json(config_path, config)
    atomic_json(run_dir / "manifest.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return

    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads), "OPENBLAS_NUM_THREADS": str(args.threads)})
    required = ["SMILES1", "SMILES2", "DeltaGsolv", "type", *SOLVENT_PHYSICS, *SOLUTE_SURFACE]
    frame = pd.read_csv(source, usecols=required)
    frame["solute"] = frame["SMILES1"].map(canonical)
    frame["solvent"] = frame["SMILES2"].map(canonical)
    frame["target"] = pd.to_numeric(frame["DeltaGsolv"], errors="coerce")
    for column in [*SOLVENT_PHYSICS, *SOLUTE_SURFACE]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["solute", "solvent", "target", *SOLVENT_PHYSICS, *SOLUTE_SURFACE]).reset_index(drop=True)
    frame["is_relative"] = frame["type"].astype(str).str.lower().eq("rel").astype(np.float32)
    solute_x = molecule_features(frame["solute"].tolist(), 512)
    solvent_x = molecule_features(frame["solvent"].tolist(), 128)
    solvent_desc = descriptor_features(frame["solvent"].tolist())
    physics_x = frame[[*SOLVENT_PHYSICS, *SOLUTE_SURFACE, "is_relative"]].to_numpy(dtype=np.float32)
    base_x = np.column_stack([solute_x, solvent_x, physics_x]).astype(np.float32)
    target_y = frame["target"].to_numpy(dtype=np.float64)
    all_indices = np.arange(len(frame), dtype=int)
    results = {}
    completed = 0
    for seed in seeds:
        checkpoint = run_dir / f"seed_{seed}" / "metrics.json"
        if checkpoint.exists():
            results[str(seed)] = json.loads(checkpoint.read_text(encoding="utf-8"))
            completed += 1
            continue
        labels = (
            named_solvent_split(
                frame["solvent"].tolist(),
                canonical(NAMED_SOLVENT_SMILES[args.test_solvent_name]),
                seed,
            )
            if args.test_solvent_name else group_random_split(frame["solvent"].tolist(), seed)
        )
        train_idx = all_indices[labels == "train"]
        valid_idx = all_indices[labels == "val"]
        test_idx = all_indices[labels == "test"]

        base_train = catboost(seed * 100, args.threads, args.iterations)
        base_train.fit(base_x[train_idx], target_y[train_idx])
        valid_base = base_train.predict(base_x[valid_idx]).astype(np.float64)
        train_pair_x, train_target_rows, train_anchor_rows, train_pair_weight = pair_arrays(frame, train_idx, train_idx, solvent_desc)
        valid_pair_x, valid_target_rows, valid_anchor_rows, _ = pair_arrays(frame, valid_idx, train_idx, solvent_desc)
        if len(train_pair_x) < 100 or len(valid_pair_x) < 30:
            raise RuntimeError("insufficient anchor pairs")
        pair_target = target_y[train_target_rows] - target_y[train_anchor_rows]
        pair_models = {
            "catboost": catboost(seed * 100 + 1, args.threads, args.iterations, depth=6),
            "huber": make_pipeline(RobustScaler(), HuberRegressor(epsilon=1.5, alpha=0.1, max_iter=1000)),
        }
        pair_models["catboost"].fit(train_pair_x, pair_target, sample_weight=train_pair_weight)
        pair_models["huber"].fit(train_pair_x, pair_target, huberregressor__sample_weight=train_pair_weight)
        candidates = {"base_only": ("base", "mean", 0.0, regression_metrics(target_y[valid_idx], valid_base)["rmse"])}
        for model_name, model in pair_models.items():
            delta = np.asarray(model.predict(valid_pair_x), dtype=np.float64)
            pair_prediction = target_y[valid_anchor_rows] + delta
            for method in ("mean", "median"):
                anchored = aggregate(valid_target_rows, pair_prediction, len(frame), method)
                eligible = np.isfinite(anchored[valid_idx])
                for weight in WEIGHTS[1:]:
                    blended = (1.0 - weight) * valid_base[eligible] + weight * anchored[valid_idx][eligible]
                    score = regression_metrics(target_y[valid_idx][eligible], blended)["rmse"]
                    candidates[f"{model_name}_{method}_{weight:.2f}"] = (model_name, method, weight, score)
        selected_name = min(candidates, key=lambda name: candidates[name][3])
        selected_model, selected_method, selected_weight, selected_val_rmse = candidates[selected_name]

        fit_idx = all_indices[labels != "test"]
        base_final = catboost(seed * 100 + 2, args.threads, args.iterations)
        base_final.fit(base_x[fit_idx], target_y[fit_idx])
        test_base = base_final.predict(base_x[test_idx]).astype(np.float64)
        fit_pair_x, fit_target_rows, fit_anchor_rows, fit_pair_weight = pair_arrays(frame, fit_idx, fit_idx, solvent_desc)
        test_pair_x, test_target_rows, test_anchor_rows, _ = pair_arrays(frame, test_idx, fit_idx, solvent_desc)
        final_models = {
            "catboost": catboost(seed * 100 + 3, args.threads, args.iterations, depth=6),
            "huber": make_pipeline(RobustScaler(), HuberRegressor(epsilon=1.5, alpha=0.1, max_iter=1000)),
        }
        final_models["catboost"].fit(fit_pair_x, target_y[fit_target_rows] - target_y[fit_anchor_rows], sample_weight=fit_pair_weight)
        final_models["huber"].fit(fit_pair_x, target_y[fit_target_rows] - target_y[fit_anchor_rows], huberregressor__sample_weight=fit_pair_weight)
        if selected_model == "base":
            anchored_test = np.full(len(frame), np.nan)
        else:
            test_delta = np.asarray(final_models[selected_model].predict(test_pair_x), dtype=np.float64)
            anchored_test = aggregate(test_target_rows, target_y[test_anchor_rows] + test_delta, len(frame), selected_method)
        eligible = np.isfinite(anchored_test[test_idx])
        final_prediction = test_base.copy()
        if selected_model != "base":
            final_prediction[eligible] = (1.0 - selected_weight) * test_base[eligible] + selected_weight * anchored_test[test_idx][eligible]
        base_metric = regression_metrics(target_y[test_idx][eligible], test_base[eligible])
        anchor_metric = regression_metrics(target_y[test_idx][eligible], final_prediction[eligible])
        improvement = (base_metric["rmse"] - anchor_metric["rmse"]) / base_metric["rmse"]
        prediction_frame = pd.DataFrame({
            "row_index": test_idx, "solute": frame.loc[test_idx, "solute"].to_numpy(),
            "solvent": frame.loc[test_idx, "solvent"].to_numpy(), "target": target_y[test_idx],
            "eligible": eligible, "base_prediction": test_base, "anchor_prediction": final_prediction,
        })
        prediction_path = checkpoint.parent / "predictions.csv"
        atomic_csv(prediction_path, prediction_frame)
        result = {
            "seed": seed, "selected_on_validation": selected_name, "selected_validation_rmse": selected_val_rmse,
            "test_solvent_name": args.test_solvent_name,
            "test_rows": int(len(test_idx)), "eligible_test_rows": int(eligible.sum()),
            "coverage": float(eligible.mean()), "base_metrics_same_rows": base_metric,
            "anchor_metrics_same_rows": anchor_metric, "relative_rmse_improvement": float(improvement),
            "large_gain_gate_passed": bool(eligible.mean() >= 0.7 and improvement >= 0.1),
            "pair_counts": {"train": int(len(train_pair_x)), "fit": int(len(fit_pair_x)), "test": int(len(test_pair_x))},
            "prediction_sha256": sha256(prediction_path),
        }
        atomic_json(checkpoint, result)
        results[str(seed)] = result
        completed += 1
        marker = run_dir / "injected_failure_seen.txt"
        if args.fault_after_seeds is not None and completed >= args.fault_after_seeds and not marker.exists():
            marker.write_text(f"seed={seed}\n", encoding="utf-8")
            raise SystemExit(42)
    final = {**config, "status": "complete", "validated_rows": int(len(frame)), "results": results,
             "all_seeds_passed": bool(all(result["large_gain_gate_passed"] for result in results.values()))}
    atomic_json(run_dir / "metrics.json", final)
    atomic_json(run_dir / "manifest.json", final)
    print(json.dumps(final, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

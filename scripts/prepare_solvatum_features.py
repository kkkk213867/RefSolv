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
from rdkit.Chem.Scaffolds import MurckoScaffold


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STRUCTURES_SHA256 = "5db2db426c714fef77b861096341abaeb6aa67aeb59c232de22e9e0c2b4bb2f9"
EXPECTED_ANCHORS_SHA256 = "ec31bf47fda4eea6dbc67772e67f7aaf1c2e73d81c265303b840de3c78ad4282"
EXPECTED_WORKBOOK_SHA256 = "a68bb5ba4f120846f8250cb79f18afd6439cebba4e7d418f2e54ba38919d91b7"
TARGETS = {
    "hexadecane": "CCCCCCCCCCCCCCCC",
    "carbon_tetrachloride": "ClC(Cl)(Cl)Cl",
    "chloroform": "ClC(Cl)Cl",
}
TARGET_SOLVENTS = set(TARGETS.values())
SEEDS = (11, 22, 33, 44, 55)
BLEND_WEIGHTS = (0.25, 0.50, 0.75, 1.00)
ALLOWED_ATOMIC_NUMBERS = {6, 7, 8, 9, 15, 16, 17, 35, 53}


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


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def canonical(value: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(value))
    if molecule is None:
        return None
    return Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)


def eligible(value: str) -> bool:
    molecule = Chem.MolFromSmiles(str(value))
    if molecule is None or Chem.GetFormalCharge(molecule) != 0 or molecule.GetNumHeavyAtoms() < 2:
        return False
    return all(atom.GetAtomicNum() in ALLOWED_ATOMIC_NUMBERS for atom in molecule.GetAtoms())


def rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(target - prediction))))


def molecule_features(smiles: list[str], bits: int) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    output = np.empty((len(smiles), bits + 10), dtype=np.float32)
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"invalid SMILES at row {index}: {value}")
        output[index, :bits] = generator.GetFingerprintAsNumPy(molecule)
        output[index, bits:] = [
            Descriptors.MolWt(molecule),
            Crippen.MolLogP(molecule),
            rdMolDescriptors.CalcTPSA(molecule),
            Lipinski.NumHDonors(molecule),
            Lipinski.NumHAcceptors(molecule),
            Lipinski.NumRotatableBonds(molecule),
            rdMolDescriptors.CalcFractionCSP3(molecule),
            rdMolDescriptors.CalcNumRings(molecule),
            molecule.GetNumHeavyAtoms(),
            rdMolDescriptors.CalcNumAromaticRings(molecule),
        ]
    return output


def grouped_folds(smiles: list[str], count: int = 5) -> np.ndarray:
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"invalid SMILES: {value}")
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=True)
        if not scaffold:
            hetero = sum(atom.GetAtomicNum() not in (1, 6) for atom in molecule.GetAtoms())
            scaffold = (
                f"ACYCLIC:h{molecule.GetNumHeavyAtoms()}:x{hetero}:"
                f"r{rdMolDescriptors.CalcNumRings(molecule)}"
            )
        groups.setdefault(scaffold, []).append(index)
    bins: list[list[int]] = [[] for _ in range(count)]
    for indices in sorted(groups.values(), key=lambda rows: (-len(rows), rows[0])):
        destination = min(range(count), key=lambda fold: (len(bins[fold]), fold))
        bins[destination].extend(indices)
    assignment = np.empty(len(smiles), dtype=np.int64)
    for fold, indices in enumerate(bins):
        assignment[indices] = fold
    return assignment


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


def catboost(seed: int, threads: int, iterations: int, depth: int = 6):
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=0.04,
        l2_leaf_reg=12.0,
        random_strength=0.4,
        loss_function="RMSE",
        random_seed=seed,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )


def prepare_features(root: Path, run_dir: Path) -> dict[str, object]:
    data_dir = root / "data/processed/solvatum"
    structures = pd.read_csv(data_dir / "blind_target_structures.csv")
    external_anchors = pd.read_csv(data_dir / "blind_non_target_anchors.csv")
    workbook = root / "data/raw/CombiSolv-Exp.xlsx"
    combi = pd.read_excel(
        workbook,
        sheet_name="data",
        usecols=["smiles_solvent", "smiles_solute", "dGsolv_avg [kcal/mol]"],
        engine="openpyxl",
    )
    combi["solvent"] = combi["smiles_solvent"].map(canonical)
    combi["solute"] = combi["smiles_solute"].map(canonical)
    combi["dg"] = pd.to_numeric(combi["dGsolv_avg [kcal/mol]"], errors="coerce")
    combi = combi.dropna(subset=["solvent", "solute", "dg"])
    combi = combi.loc[combi["solute"].map(eligible)]
    summary: dict[str, object] = {}
    for target, target_solvent in TARGETS.items():
        target_dir = run_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        train = (
            combi.loc[combi["solvent"] == target_solvent, ["solute", "dg"]]
            .groupby("solute", as_index=False)["dg"]
            .mean()
            .sort_values("solute")
            .reset_index(drop=True)
        )
        external = structures.loc[structures["target"] == target].reset_index(drop=True)
        train_lookup = {value: index for index, value in enumerate(train["solute"])}
        external_lookup = {value: index for index, value in enumerate(external["external_id"])}
        train_anchors = combi.loc[
            combi["solute"].isin(train_lookup) & ~combi["solvent"].isin(TARGET_SOLVENTS),
            ["solute", "solvent", "dg"],
        ]
        train_anchors = (
            train_anchors.groupby(["solute", "solvent"], as_index=False)["dg"]
            .mean()
            .reset_index(drop=True)
        )
        train_anchors["solute_index"] = train_anchors["solute"].map(train_lookup).astype(int)
        ext_anchors = external_anchors.loc[external_anchors["target"] == target].copy()
        ext_anchors["solute_index"] = ext_anchors["external_id"].map(external_lookup).astype(int)
        train_pair_counts = train_anchors.groupby("solute_index").size()
        train_anchors["sample_weight"] = train_anchors["solute_index"].map(
            lambda index: 1.0 / float(train_pair_counts.loc[index])
        )
        train_x = molecule_features(train["solute"].tolist(), 512)
        external_x = molecule_features(external["solute"].tolist(), 512)
        train_pair_solute_x = molecule_features(train_anchors["solute"].tolist(), 512)
        train_pair_solvent_x = molecule_features(train_anchors["solvent"].tolist(), 128)
        ext_pair_solute_x = molecule_features(ext_anchors["solute"].tolist(), 512)
        ext_pair_solvent_x = molecule_features(ext_anchors["anchor_solvent"].tolist(), 128)
        folds = grouped_folds(train["solute"].tolist())
        feature_path = target_dir / "features.npz"
        atomic_npz(
            feature_path,
            train_x=train_x,
            train_y=train["dg"].to_numpy(dtype=np.float64),
            folds=folds,
            train_pair_solute_x=train_pair_solute_x,
            train_pair_solvent_x=train_pair_solvent_x,
            train_pair_anchor=train_anchors["dg"].to_numpy(dtype=np.float64),
            train_pair_index=train_anchors["solute_index"].to_numpy(dtype=np.int64),
            train_pair_weight=train_anchors["sample_weight"].to_numpy(dtype=np.float64),
            external_x=external_x,
            ext_pair_solute_x=ext_pair_solute_x,
            ext_pair_solvent_x=ext_pair_solvent_x,
            ext_pair_anchor=ext_anchors["anchor_dg_kcal_mol"].to_numpy(dtype=np.float64),
            ext_pair_index=ext_anchors["solute_index"].to_numpy(dtype=np.int64),
        )
        metadata_path = target_dir / "external_metadata.csv"
        atomic_csv(metadata_path, external)
        summary[target] = {
            "train_target_rows": len(train),
            "train_target_with_anchor": int(train_anchors["solute_index"].nunique()),
            "train_anchor_rows": len(train_anchors),
            "external_rows": len(external),
            "external_with_anchor": int(ext_anchors["solute_index"].nunique()),
            "external_anchor_rows": len(ext_anchors),
            "feature_sha256": sha256(feature_path),
            "external_metadata_sha256": sha256(metadata_path),
        }
    atomic_json(run_dir / "feature_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="solvatum_multitarget_frozen_v1")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--fault-after-base-folds", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 50 <= args.iterations <= 1000:
        raise SystemExit("invalid resource request")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    data_dir = root / "data/processed/solvatum"
    structures_path = data_dir / "blind_target_structures.csv"
    anchors_path = data_dir / "blind_non_target_anchors.csv"
    sealed_manifest_path = data_dir / "sealed_manifest.json"
    workbook = root / "data/raw/CombiSolv-Exp.xlsx"
    if (
        sha256(structures_path) != EXPECTED_STRUCTURES_SHA256
        or sha256(anchors_path) != EXPECTED_ANCHORS_SHA256
        or sha256(workbook) != EXPECTED_WORKBOOK_SHA256
    ):
        raise RuntimeError("frozen source artifact hash changed")
    sealed = json.loads(sealed_manifest_path.read_text(encoding="utf-8"))
    if sealed.get("target_logk_values_read") is not False or sealed.get("status") != "sealed_complete":
        raise RuntimeError("external target labels are not proven sealed")
    run_dir = root / "runs/external_holdout" / args.run_tag
    manifest = {
        "status": "audit_only" if args.audit_only else "running",
        "phase": "multitarget_model_selection_and_prediction_freeze",
        "device": "cpu",
        "threads": args.threads,
        "iterations": args.iterations,
        "targets": TARGETS,
        "seeds": list(SEEDS),
        "external_target_logk_values_read": False,
        "structures_sha256": EXPECTED_STRUCTURES_SHA256,
        "anchors_sha256": EXPECTED_ANCHORS_SHA256,
    }
    atomic_json(run_dir / "manifest.json", manifest)
    if args.audit_only:
        print(json.dumps(manifest, indent=2))
        return
    feature_summary_path = run_dir / "feature_summary.json"
    if not feature_summary_path.exists():
        feature_summary = prepare_features(root, run_dir)
    else:
        feature_summary = json.loads(feature_summary_path.read_text(encoding="utf-8"))
    if args.features_only:
        print(json.dumps(feature_summary, indent=2))
        return

    all_outputs = []
    target_results: dict[str, object] = {}
    completed_base_folds = 0
    for target in TARGETS:
        target_dir = run_dir / target
        saved = np.load(target_dir / "features.npz")
        train_x = saved["train_x"]
        train_y = saved["train_y"]
        folds = saved["folds"]
        pair_index = saved["train_pair_index"].astype(int)
        base_state_path = target_dir / "base_oof.npz"
        base_oof = np.full(len(train_y), np.nan, dtype=np.float64)
        if base_state_path.exists():
            base_oof = np.load(base_state_path)["base_oof"]
        for fold in range(5):
            validation = folds == fold
            if np.isfinite(base_oof[validation]).all():
                completed_base_folds += 1
                continue
            model = catboost(20261102 + fold, args.threads, args.iterations, depth=6)
            model.fit(train_x[~validation], train_y[~validation])
            base_oof[validation] = model.predict(train_x[validation])
            atomic_npz(base_state_path, base_oof=base_oof)
            completed_base_folds += 1
            atomic_json(
                run_dir / "state.json",
                {
                    "status": "running",
                    "stage": "base_oof",
                    "target": target,
                    "fold": fold,
                    "completed_base_folds": completed_base_folds,
                },
            )
            marker = run_dir / "injected_base_fold_failure_seen.txt"
            if (
                args.fault_after_base_folds is not None
                and completed_base_folds >= args.fault_after_base_folds
                and not marker.exists()
            ):
                marker.write_text(f"target={target} fold={fold}\n", encoding="utf-8")
                raise SystemExit(42)

        train_pair_x = np.column_stack(
            [
                saved["train_pair_solute_x"],
                saved["train_pair_solvent_x"],
                saved["train_pair_anchor"],
                base_oof[pair_index],
                saved["train_pair_anchor"] - base_oof[pair_index],
            ]
        ).astype(np.float32)
        pair_target = train_y[pair_index] - base_oof[pair_index]
        pair_state_path = target_dir / "pair_oof.npz"
        pair_oof = np.full(len(pair_index), np.nan, dtype=np.float64)
        if pair_state_path.exists():
            pair_oof = np.load(pair_state_path)["pair_oof"]
        for fold in range(5):
            validation = folds[pair_index] == fold
            if not validation.any() or np.isfinite(pair_oof[validation]).all():
                continue
            training = ~validation
            model = catboost(20261202 + fold, args.threads, args.iterations, depth=6)
            model.fit(
                train_pair_x[training],
                pair_target[training],
                sample_weight=saved["train_pair_weight"][training],
            )
            pair_oof[validation] = model.predict(train_pair_x[validation])
            atomic_npz(pair_state_path, pair_oof=pair_oof)
            atomic_json(
                run_dir / "state.json",
                {"status": "running", "stage": "pair_oof", "target": target, "fold": fold},
            )
        eligible_indices = np.sort(np.unique(pair_index))
        candidate_predictions = {"base_only": base_oof[eligible_indices]}
        for method in ("mean", "median"):
            residual = aggregate(pair_index, pair_oof, len(train_y), method)[eligible_indices]
            anchor_prediction = base_oof[eligible_indices] + residual
            for weight in BLEND_WEIGHTS:
                candidate_predictions[f"pair_{method}_blend_{weight:.2f}"] = (
                    (1.0 - weight) * base_oof[eligible_indices] + weight * anchor_prediction
                )
        metrics = {
            name: rmse(train_y[eligible_indices], prediction)
            for name, prediction in candidate_predictions.items()
        }
        selected = min(metrics, key=metrics.get)
        selected_method = "median" if "median" in selected else "mean"
        selected_weight = float(selected.rsplit("_", 1)[-1]) if selected != "base_only" else 0.0

        external_x = saved["external_x"]
        ext_pair_index = saved["ext_pair_index"].astype(int)
        external_metadata = pd.read_csv(target_dir / "external_metadata.csv")
        base_members = {}
        method_members = {}
        for seed in SEEDS:
            base_model = catboost(seed, args.threads, args.iterations, depth=6)
            base_model.fit(train_x, train_y)
            external_base = np.asarray(base_model.predict(external_x), dtype=np.float64)
            base_members[f"base_seed_{seed}"] = external_base
            prediction = external_base.copy()
            if selected != "base_only" and len(ext_pair_index):
                pair_model = catboost(seed + 1000, args.threads, args.iterations, depth=6)
                pair_model.fit(
                    train_pair_x,
                    pair_target,
                    sample_weight=saved["train_pair_weight"],
                )
                ext_pair_x = np.column_stack(
                    [
                        saved["ext_pair_solute_x"],
                        saved["ext_pair_solvent_x"],
                        saved["ext_pair_anchor"],
                        external_base[ext_pair_index],
                        saved["ext_pair_anchor"] - external_base[ext_pair_index],
                    ]
                ).astype(np.float32)
                pair_residual = np.asarray(pair_model.predict(ext_pair_x), dtype=np.float64)
                residual = aggregate(
                    ext_pair_index, pair_residual, len(external_metadata), selected_method
                )
                available = np.isfinite(residual)
                prediction[available] += selected_weight * residual[available]
            method_members[f"seed_{seed}"] = prediction
        for name, values in base_members.items():
            external_metadata[name] = values
        for name, values in method_members.items():
            external_metadata[name] = values
        external_metadata["base_ensemble"] = np.column_stack(
            list(base_members.values())
        ).mean(axis=1)
        external_metadata["ensemble_prediction"] = np.column_stack(
            list(method_members.values())
        ).mean(axis=1)
        all_outputs.append(external_metadata)
        target_results[target] = {
            **feature_summary[target],
            "eligible_cv_solutes": int(len(eligible_indices)),
            "cv_metrics": metrics,
            "selected_candidate": selected,
            "selected_cv_rmse": metrics[selected],
            "base_cv_rmse": metrics["base_only"],
            "relative_cv_gain": 1.0 - metrics[selected] / metrics["base_only"],
        }

    output = pd.concat(all_outputs, ignore_index=True)
    prediction_path = run_dir / "frozen_external_predictions.csv"
    atomic_csv(prediction_path, output)
    result = {
        **manifest,
        "status": "frozen_complete",
        "target_results": target_results,
        "external_rows": len(output),
        "prediction_sha256": sha256(prediction_path),
        "external_target_logk_values_read": False,
    }
    atomic_json(run_dir / "frozen_config.json", result)
    atomic_json(run_dir / "manifest.json", result)
    atomic_json(run_dir / "state.json", {"status": "frozen_complete", "targets": list(TARGETS)})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

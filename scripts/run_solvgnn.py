from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solvgnn_compatibility import EXPECTED_COMMIT, install_import_shims
from core_features import (
    SOURCE_SHA256,
    atomic_csv,
    atomic_json,
    canonical,
    group_random_split,
    regression_metrics,
    sha256,
)


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SEEDS = {47, 71, 97, 113, 131}
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
CHECKPOINT_INTERVAL = 5
SCHEDULER_FACTOR = 0.4
RDKIT_GRAPH_SEED = 0


def atomic_torch_save(path: Path, value: object) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def seed_everything(seed: int) -> None:
    global RDKIT_GRAPH_SEED
    import torch
    from rdkit import rdBase

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rdBase.SeedRandomNumberGenerator(seed)
    RDKIT_GRAPH_SEED = int(seed)


def fixed_species(frame: pd.DataFrame, train_indices: np.ndarray) -> list[str]:
    from rdkit import Chem

    species: set[str] = set()
    for index in train_indices:
        for column in ("SMILES1", "SMILES2"):
            molecule = Chem.AddHs(Chem.MolFromSmiles(str(frame.at[index, column])))
            species.update(atom.GetSymbol() for atom in molecule.GetAtoms())
    return sorted(species)


def load_official(official: Path):
    install_import_shims()
    sys.path.insert(0, str(official))
    from gnn.data import dataset as dataset_module
    from gnn.data.dataloader import DataLoaderSolvation
    from gnn.data.dataset import SolvationDataset, Subset
    from gnn.data.featurizer import (
        BondAsNodeFeaturizerFull,
        SolventAtomFeaturizer,
        SolventGlobalFeaturizer,
    )
    from gnn.data.grapher import HeteroMoleculeGraph
    from gnn.model.gated_solv_network import InteractionMap

    return {
        "dataset_module": dataset_module,
        "DataLoaderSolvation": DataLoaderSolvation,
        "SolvationDataset": SolvationDataset,
        "Subset": Subset,
        "BondAsNodeFeaturizerFull": BondAsNodeFeaturizerFull,
        "SolventAtomFeaturizer": SolventAtomFeaturizer,
        "SolventGlobalFeaturizer": SolventGlobalFeaturizer,
        "HeteroMoleculeGraph": HeteroMoleculeGraph,
        "InteractionMap": InteractionMap,
    }


def build_dataset(
    frame: pd.DataFrame,
    species: list[str],
    known_label_indices: np.ndarray,
    official_api: dict[str, object],
):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    dataset_module = official_api["dataset_module"]
    original_species = dataset_module.get_dataset_species
    dataset_module.get_dataset_species = lambda _: species

    def molecule(smiles: str, name: str):
        value = Chem.AddHs(Chem.MolFromSmiles(str(smiles)))
        if value is None:
            raise RuntimeError(f"invalid MNSol SMILES: {smiles}")
        value.SetProp("_Name", name)
        return value

    molecules = [
        (
            molecule(row.SMILES1, f"solute_{index}"),
            molecule(row.SMILES2, f"solvent_{index}"),
        )
        for index, row in frame.iterrows()
    ]
    atom = official_api["SolventAtomFeaturizer"]
    bond = official_api["BondAsNodeFeaturizerFull"]
    global_feature = official_api["SolventGlobalFeaturizer"]
    grapher_type = official_api["HeteroMoleculeGraph"]

    def grapher(dielectric: bool):
        return grapher_type(
            atom(partial_charges=None),
            bond(length_featurizer=None, dative=False),
            global_feature(
                dielectric_constant=True if dielectric else None,
                # Match the released SolvGNN train_args.yaml. These two RDKit
                # descriptors are graph-level inputs for both molecules.
                mol_volume=True,
                mol_refract=True,
            ),
            self_loop=True,
        )

    dataset_labels = np.zeros(len(frame), dtype=np.float32)
    dataset_labels[known_label_indices] = frame.loc[
        known_label_indices, "target"
    ].to_numpy(dtype=np.float32)
    original_embed = AllChem.EmbedMolecule
    embed_counter = 0

    def deterministic_embed(mol, *args, **kwargs):
        nonlocal embed_counter
        if "randomSeed" not in kwargs:
            kwargs["randomSeed"] = int((RDKIT_GRAPH_SEED + embed_counter) % 2_147_483_647)
        embed_counter += 1
        return original_embed(mol, *args, **kwargs)

    AllChem.EmbedMolecule = deterministic_embed
    try:
        dataset = official_api["SolvationDataset"](
            solute_grapher=grapher(False),
            solvent_grapher=grapher(True),
            molecules=molecules,
            labels=dataset_labels,
            solute_extra_features=None,
            solvent_extra_features=frame["eps"].to_numpy(dtype=np.float32),
            feature_transformer=False,
            label_transformer=False,
        )
    finally:
        AllChem.EmbedMolecule = original_embed
        dataset_module.get_dataset_species = original_species
    return dataset


def make_model(dataset, official_api: dict[str, object]):
    model = official_api["InteractionMap"](
        solute_in_feats=dataset.feature_sizes[0],
        solvent_in_feats=dataset.feature_sizes[1],
        embedding_size=48,
        gated_num_layers=3,
        gated_hidden_size=[800, 800, 800],
        gated_num_fc_layers=3,
        gated_graph_norm=0,
        gated_batch_norm=0,
        gated_activation="LeakyReLU",
        gated_residual=1,
        gated_dropout=0.0,
        num_lstm_iters=6,
        num_lstm_layers=3,
        set2set_ntypes_direct=["global"],
        fc_num_layers=4,
        fc_hidden_size=[1600, 800, 400, 200],
        fc_batch_norm=0,
        fc_activation="LeakyReLU",
        fc_dropout=0.5,
        outdim=1,
        conv="GatedGCNConv",
    )
    return model


def batch_forward(model, solute_graph, solvent_graph, labels):
    nodes = ("atom", "bond", "global")
    solute_features = {
        node: solute_graph.nodes[node].data["feat"] for node in nodes
    }
    solvent_features = {
        node: solvent_graph.nodes[node].data["feat"] for node in nodes
    }
    return model(
        solute_graph,
        solvent_graph,
        solute_features,
        solvent_features,
        labels["solute_norm_atom"],
        labels["solute_norm_bond"],
        labels["solvent_norm_atom"],
        labels["solvent_norm_bond"],
    ).view(-1)


def train_epoch(model, loader, optimizer) -> tuple[float, float]:
    import torch

    model.train()
    losses: list[float] = []
    absolute = 0.0
    count = 0
    for solute_graph, solvent_graph, labels in loader:
        target = labels["value"].view(-1)
        prediction = batch_forward(model, solute_graph, solvent_graph, labels)
        loss = torch.nn.functional.mse_loss(prediction, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        absolute += float(torch.abs(prediction.detach() - target).sum())
        count += len(target)
    return float(np.mean(losses)), absolute / count


def predict(model, loader, label_scaler) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    ids: list[int] = []
    values: list[float] = []
    with torch.no_grad():
        for solute_graph, solvent_graph, labels in loader:
            prediction = batch_forward(model, solute_graph, solvent_graph, labels)
            prediction = label_scaler.inverse_transform(prediction.cpu())
            ids.extend(int(value) for value in labels["id"])
            values.extend(float(value) for value in prediction)
    return np.asarray(ids, dtype=int), np.asarray(values, dtype=np.float64)


def rng_state() -> dict[str, object]:
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng(state: dict[str, object]) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def fit_selection(
    model,
    train_loader,
    validation_loader,
    label_scaler,
    run_dir: Path,
    max_epochs: int,
    patience: int,
    fault_after_epoch: int | None,
) -> tuple[int, list[dict[str, float]]]:
    import torch

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=50
    )
    latest_path = run_dir / "selection_latest.pt"
    best_path = run_dir / "selection_best.pt"
    start_epoch = 0
    best_mae = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history: list[dict[str, float]] = []
    if latest_path.exists():
        checkpoint = torch.load(latest_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        restore_rng(checkpoint["rng"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_mae = float(checkpoint["best_mae"])
        best_epoch = int(checkpoint["best_epoch"])
        bad_epochs = int(checkpoint["bad_epochs"])
        history = checkpoint["history"]
    for epoch in range(start_epoch, max_epochs):
        started = time.time()
        loss, train_mae_scaled = train_epoch(model, train_loader, optimizer)
        validation_ids, validation_prediction = predict(
            model, validation_loader, label_scaler
        )
        validation_target = np.asarray(
            [validation_loader.dataset.dataset.labels[index]["value"] for index in validation_ids]
        ).reshape(-1)
        # Validation labels are never normalized in the selection dataset.
        validation_mae = float(np.mean(np.abs(validation_prediction - validation_target)))
        scheduler.step(validation_mae)
        improved = validation_mae < best_mae
        if improved:
            best_mae = validation_mae
            best_epoch = epoch
            bad_epochs = 0
            atomic_torch_save(
                best_path,
                {"model": copy.deepcopy(model.state_dict()), "epoch": epoch, "validation_mae": best_mae},
            )
        else:
            bad_epochs += 1
        history.append(
            {
                "epoch": epoch,
                "loss": loss,
                "train_mae_scaled": train_mae_scaled,
                "validation_mae": validation_mae,
                "seconds": time.time() - started,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        should_checkpoint = (
            epoch == 0
            or (epoch + 1) % CHECKPOINT_INTERVAL == 0
            or bad_epochs >= patience
            or epoch == max_epochs - 1
        )
        if should_checkpoint:
            atomic_torch_save(
                latest_path,
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": rng_state(),
                    "epoch": epoch,
                    "best_mae": best_mae,
                    "best_epoch": best_epoch,
                    "bad_epochs": bad_epochs,
                    "history": history,
                },
            )
        marker = run_dir / f"injected_selection_epoch_{epoch}.txt"
        if fault_after_epoch == epoch and not marker.exists():
            marker.write_text("exit_code=42\n", encoding="utf-8")
            raise SystemExit(42)
        if bad_epochs >= patience:
            break
    if best_epoch < 0 or not best_path.exists():
        raise RuntimeError("selection stage produced no best checkpoint")
    return best_epoch, history


def fit_final(model, loader, run_dir: Path, epochs: int) -> list[dict[str, float]]:
    import torch

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
    latest_path = run_dir / "final_latest.pt"
    final_path = run_dir / "final_model.pt"
    start_epoch = 0
    history: list[dict[str, float]] = []
    if latest_path.exists():
        checkpoint = torch.load(latest_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng(checkpoint["rng"])
        start_epoch = int(checkpoint["epoch"]) + 1
        history = checkpoint["history"]
    for epoch in range(start_epoch, epochs):
        started = time.time()
        loss, train_mae_scaled = train_epoch(model, loader, optimizer)
        history.append(
            {
                "epoch": epoch,
                "loss": loss,
                "train_mae_scaled": train_mae_scaled,
                "seconds": time.time() - started,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        if epoch == 0 or (epoch + 1) % CHECKPOINT_INTERVAL == 0 or epoch == epochs - 1:
            atomic_torch_save(
                latest_path,
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": rng_state(),
                    "epoch": epoch,
                    "history": history,
                },
            )
    atomic_torch_save(final_path, {"model": model.state_dict(), "epochs": epochs})
    return history


def analytic_predictions(
    frame: pd.DataFrame,
    query_indices: np.ndarray,
    anchor_indices: np.ndarray,
    base: np.ndarray,
    aggregation: str,
) -> tuple[np.ndarray, np.ndarray]:
    target = frame["target"].to_numpy(dtype=np.float64)
    anchors: dict[str, list[int]] = {}
    for index in anchor_indices:
        anchors.setdefault(str(frame.at[index, "solute"]), []).append(int(index))
    output = np.full(len(query_indices), np.nan, dtype=np.float64)
    eligible = np.zeros(len(query_indices), dtype=bool)
    for position, query in enumerate(query_indices):
        candidates = anchors.get(str(frame.at[query, "solute"]), [])
        if not candidates:
            continue
        values = np.asarray(
            [base[query] + target[anchor] - base[anchor] for anchor in candidates],
            dtype=np.float64,
        )
        output[position] = float(
            np.median(values) if aggregation == "median" else np.mean(values)
        )
        eligible[position] = True
    return output, eligible


def choose_analytic(
    frame: pd.DataFrame,
    validation_indices: np.ndarray,
    train_indices: np.ndarray,
    base: np.ndarray,
) -> dict[str, object]:
    target = frame["target"].to_numpy(dtype=np.float64)
    best: dict[str, object] | None = None
    for aggregation in ("mean", "median"):
        analytic, eligible = analytic_predictions(
            frame, validation_indices, train_indices, base, aggregation
        )
        for blend in BLENDS:
            prediction = (
                (1.0 - blend) * base[validation_indices][eligible]
                + blend * analytic[eligible]
            )
            rmse = regression_metrics(target[validation_indices][eligible], prediction)["rmse"]
            candidate = {
                "aggregation": aggregation,
                "blend": blend,
                "validation_rmse": rmse,
                "eligible_rows": int(eligible.sum()),
            }
            if best is None or rmse < float(best["validation_rmse"]):
                best = candidate
    if best is None:
        raise RuntimeError("no eligible validation anchors")
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-selection-epoch", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"refusing unexpected root: {root}")
    if args.seed not in SEEDS:
        raise SystemExit("seed outside frozen confirmation set")
    if not 1 <= args.threads <= 32 or not 1 <= args.max_epochs <= 1000:
        raise SystemExit("invalid bounded resource request")
    if not 1 <= args.patience <= args.max_epochs or not 1 <= args.batch_size <= 100:
        raise SystemExit("invalid training request")
    if args.smoke and args.max_epochs > 3:
        raise SystemExit("smoke is limited to three epochs")
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if not args.audit_only and (affinity is None or affinity > args.threads):
        raise SystemExit(f"CPU affinity is not safely bounded: {affinity}")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    source = root / "data/raw/mnsol.csv"
    if sha256(source) != SOURCE_SHA256:
        raise RuntimeError("MNSol source hash mismatch")
    official = root / "external/solvgnn"
    from upstream_source import verify_solvgnn
    commit = verify_solvgnn(official)
    if commit != EXPECTED_COMMIT:
        raise RuntimeError(f"unexpected SolvGNN commit: {commit}")
    released_args = official / "trained_models/random_split/38/train_args.yaml"
    if not released_args.exists():
        raise RuntimeError("released SolvGNN train_args.yaml is missing")
    run_dir = root / "runs/baselines/solvgnn" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "dataset": "MNSol-2486",
        "source_sha256": SOURCE_SHA256,
        "official_commit": commit,
        "seed": args.seed,
        "protocol": "frozen solvent-group 8:1:1; validation-selected epoch; final refit on train+validation; test labels evaluation-only",
        "variant": "official released SolvGNN formal-charge + dielectric/volume/refractivity + cross-interaction-map architecture",
        "released_train_args_sha256": sha256(released_args),
        "global_features": {
            "solute": ["molecular_volume", "molar_refractivity"],
            "solvent": ["dielectric_constant", "molecular_volume", "molar_refractivity"],
        },
        "randomness": {
            "python_numpy_torch_seed": args.seed,
            "rdkit_graph_seed": args.seed,
            "final_refit_seed_offset": 1_000_000,
        },
        "optimizer": {
            "name": "Adam",
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
        },
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "mode": "min",
            "factor": SCHEDULER_FACTOR,
            "patience": 50,
        },
        "pretrained_checkpoint_used": False,
        "pretrained_checkpoint_exclusion": "official checkpoint training set includes MNSol",
        "device": "cpu",
        "gpu_visible": False,
        "threads": args.threads,
        "cpu_affinity_count": affinity,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "smoke": args.smoke,
        "performance_eligible": not args.smoke,
        "official_source_modified": False,
        "test_targets_masked_during_graph_training": True,
        "portability_adaptations": [
            "unused DGL private import shim",
            "unused xTB import shim because formal charges are used",
            "hard-coded DGL graph cuda:0 transfers remain on CPU when CUDA is hidden",
            "explicit per-call RDKit EmbedMolecule seeds for reproducible molecular-volume features",
        ],
    }
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        comparable = lambda value: {key: item for key, item in value.items() if key != "status"}
        if comparable(previous) != comparable(config):
            raise RuntimeError("configuration changed after checkpoint creation")
    else:
        atomic_json(config_path, config)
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

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seed_everything(args.seed)
    frame = pd.read_csv(source)
    frame["solute"] = frame["SMILES1"].map(canonical)
    frame["solvent"] = frame["SMILES2"].map(canonical)
    frame["target"] = pd.to_numeric(frame["DeltaGsolv"], errors="raise")
    frame["eps"] = pd.to_numeric(frame["eps"], errors="raise")
    labels = group_random_split(frame["solvent"].tolist(), args.seed)
    indices = np.arange(len(frame), dtype=int)
    train_indices = indices[labels == "train"]
    validation_indices = indices[labels == "val"]
    test_indices = indices[labels == "test"]
    if args.smoke:
        train_indices = train_indices[:128]
        validation_indices = validation_indices[:48]
        test_indices = test_indices[:48]
    fit_indices = np.concatenate([train_indices, validation_indices])
    species = fixed_species(frame, train_indices)
    official_api = load_official(official)

    selection_dataset = build_dataset(
        frame,
        species,
        np.concatenate([train_indices, validation_indices]),
        official_api,
    )
    subset_type = official_api["Subset"]
    trainset = subset_type(selection_dataset, train_indices)
    validationset = subset_type(selection_dataset, validation_indices)
    solute_scaler, solvent_scaler = trainset.normalize_features()
    validationset.normalize_features(solute_scaler, solvent_scaler)
    label_scaler = trainset.normalize_labels()
    loader_type = official_api["DataLoaderSolvation"]
    train_loader = loader_type(trainset, batch_size=args.batch_size, shuffle=True)
    validation_loader = loader_type(
        validationset, batch_size=args.batch_size, shuffle=False
    )
    selection_model = make_model(selection_dataset, official_api)
    parameter_count = int(sum(parameter.numel() for parameter in selection_model.parameters()))
    best_epoch, selection_history = fit_selection(
        selection_model,
        train_loader,
        validation_loader,
        label_scaler,
        run_dir,
        args.max_epochs,
        args.patience,
        args.fault_after_selection_epoch,
    )
    best = torch.load(run_dir / "selection_best.pt", map_location="cpu")
    selection_model.load_state_dict(best["model"])
    train_predict_loader = loader_type(
        trainset, batch_size=args.batch_size, shuffle=False
    )
    train_ids, train_prediction = predict(
        selection_model, train_predict_loader, label_scaler
    )
    validation_ids, validation_prediction = predict(
        selection_model, validation_loader, label_scaler
    )
    selection_base = np.full(len(frame), np.nan, dtype=np.float64)
    selection_base[train_ids] = train_prediction
    selection_base[validation_ids] = validation_prediction
    analytic_decision = choose_analytic(
        frame, validation_indices, train_indices, selection_base
    )
    atomic_json(
        run_dir / "selection_summary.json",
        {
            "best_epoch": best_epoch,
            "best_validation_mae": float(best["validation_mae"]),
            "analytic_decision": analytic_decision,
            "history": selection_history,
        },
    )

    # Rebuild raw graphs so final train+validation scaling is independent of selection.
    seed_everything(args.seed + 1_000_000)
    final_dataset = build_dataset(frame, species, fit_indices, official_api)
    fitset = subset_type(final_dataset, fit_indices)
    testset = subset_type(final_dataset, test_indices)
    fit_solute_scaler, fit_solvent_scaler = fitset.normalize_features()
    testset.normalize_features(fit_solute_scaler, fit_solvent_scaler)
    final_label_scaler = fitset.normalize_labels()
    fit_loader = loader_type(fitset, batch_size=args.batch_size, shuffle=True)
    fit_predict_loader = loader_type(fitset, batch_size=args.batch_size, shuffle=False)
    test_loader = loader_type(testset, batch_size=args.batch_size, shuffle=False)
    final_model = make_model(final_dataset, official_api)
    final_history = fit_final(final_model, fit_loader, run_dir, best_epoch + 1)
    fit_ids, fit_prediction = predict(final_model, fit_predict_loader, final_label_scaler)
    test_ids, test_prediction = predict(final_model, test_loader, final_label_scaler)
    if not np.array_equal(test_ids, test_indices):
        raise RuntimeError("test prediction row order changed")
    base = np.full(len(frame), np.nan, dtype=np.float64)
    base[fit_ids] = fit_prediction
    base[test_ids] = test_prediction
    analytic_raw, eligible = analytic_predictions(
        frame,
        test_indices,
        fit_indices,
        base,
        str(analytic_decision["aggregation"]),
    )
    analytic_prediction = test_prediction.copy()
    blend = float(analytic_decision["blend"])
    analytic_prediction[eligible] = (
        (1.0 - blend) * test_prediction[eligible]
        + blend * analytic_raw[eligible]
    )

    # Seal target-blind model outputs before joining comparison predictions.
    sealed_path = run_dir / "sealed_predictions.csv"
    sealed = pd.DataFrame(
        {
            "row_index": test_indices,
            "solvgnn_analytic_eligible": eligible,
            "solvgnn": test_prediction,
            "solvgnn_analytic": analytic_prediction,
        }
    )
    atomic_csv(sealed_path, sealed)

    anchor_path = (
        root
        / "runs/same_information_controls/mnsol"
        / f"mnsol_seed{args.seed}_sameinfo_v1/predictions.csv"
    )
    anchor = pd.read_csv(anchor_path)
    if args.smoke:
        anchor = anchor[anchor["row_index"].isin(test_indices)]
    anchor = anchor.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(anchor["row_index"].to_numpy(dtype=int), test_indices):
        raise RuntimeError("AnchorDelta rows do not match SolvGNN test rows")
    if not np.allclose(anchor["target"], frame.loc[test_indices, "target"]):
        raise RuntimeError("AnchorDelta target alignment failed")
    anchor_eligible = anchor["anchordelta_eligible"].astype(bool).to_numpy()
    if not args.smoke and not np.array_equal(anchor_eligible, eligible):
        raise RuntimeError("SolvGNN analytic and AnchorDelta eligibility differ")
    comparison_eligible = eligible & anchor_eligible if args.smoke else eligible
    anchor_prediction = anchor["anchordelta"].to_numpy(dtype=np.float64)
    target = frame.loc[test_indices, "target"].to_numpy(dtype=np.float64)
    output = pd.DataFrame(
        {
            "row_index": test_indices,
            "solute": frame.loc[test_indices, "solute"].to_numpy(),
            "solvent": frame.loc[test_indices, "solvent"].to_numpy(),
            "target": target,
            "solvgnn_analytic_eligible": eligible,
            "anchordelta_eligible": anchor_eligible,
            "comparison_eligible": comparison_eligible,
            "solvgnn": test_prediction,
            "solvgnn_analytic": analytic_prediction,
            "anchordelta": anchor_prediction,
        }
    )
    atomic_csv(prediction_path, output)
    methods = {}
    for name, prediction in (
        ("solvgnn", test_prediction),
        ("solvgnn_analytic", analytic_prediction),
        ("anchordelta", anchor_prediction),
    ):
        methods[name] = {
            "full_test": regression_metrics(target, prediction),
            "eligible_test": regression_metrics(
                target[comparison_eligible], prediction[comparison_eligible]
            ),
        }
    result = {
        **config,
        "status": "complete",
        "parameter_count": parameter_count,
        "feature_sizes": {
            "solute": {key: int(value) for key, value in final_dataset.feature_sizes[0].items()},
            "solvent": {key: int(value) for key, value in final_dataset.feature_sizes[1].items()},
        },
        "species_from_train_only": species,
        "split_rows": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "best_epoch_zero_based": best_epoch,
        "final_refit_epochs": best_epoch + 1,
        "analytic_validation_decision": analytic_decision,
        "coverage": float(comparison_eligible.mean()),
        "eligible_rows": int(comparison_eligible.sum()),
        "methods": methods,
        "selection_history": selection_history,
        "final_history": final_history,
        "anchor_prediction_sha256": sha256(anchor_path),
        "sealed_prediction_sha256": sha256(sealed_path),
        "prediction_sha256": sha256(prediction_path),
    }
    atomic_json(metrics_path, result)
    atomic_json(run_dir / "manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

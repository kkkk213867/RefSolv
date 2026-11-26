from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COMMIT = "4d4a6c4dc5e2227a936ee7293252c8821d48a479"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def install_import_shims() -> dict[str, bool]:
    import dgl
    import dgl.batch
    import torch

    dgl_private_batch_missing = not hasattr(dgl.batch, "_batch_feat_dicts")
    if dgl_private_batch_missing:
        # Imported but unused by the released SolvGNN featurizer.
        dgl.batch._batch_feat_dicts = None

    hardcoded_cuda_neutralized = False
    if not torch.cuda.is_available():
        original_to = dgl.DGLHeteroGraph.to

        def cpu_safe_to(graph, device, *args, **kwargs):
            nonlocal hardcoded_cuda_neutralized
            if str(device).startswith("cuda"):
                hardcoded_cuda_neutralized = True
                return graph
            return original_to(graph, device, *args, **kwargs)

        dgl.DGLHeteroGraph.to = cpu_safe_to

    xtb_missing = False
    try:
        import xtb  # noqa: F401
    except ModuleNotFoundError:
        xtb_missing = True
        package = types.ModuleType("xtb")
        package.__path__ = []
        libxtb = types.ModuleType("xtb.libxtb")
        libxtb.VERBOSITY_MUTED = 0
        interface = types.ModuleType("xtb.interface")

        class UnavailableXTB:
            def __init__(self, *_: object, **__: object) -> None:
                raise RuntimeError("xTB is unavailable; partial_charges='xtb' is forbidden")

        interface.Calculator = UnavailableXTB
        interface.Param = UnavailableXTB
        sys.modules.update(
            {"xtb": package, "xtb.libxtb": libxtb, "xtb.interface": interface}
        )
    return {
        "unused_dgl_private_import_shimmed": dgl_private_batch_missing,
        "unused_xtb_import_shimmed": xtb_missing,
        "hardcoded_cuda_graph_transfer_neutralized": hardcoded_cuda_neutralized,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="solvgnn_runtime_audit_v1")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-dataset", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"refusing unexpected root: {root}")
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if not args.audit_only and (affinity is None or affinity > 4):
        raise SystemExit(f"CPU affinity is not safely bounded: {affinity}")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    official = root / "external/solvgnn"
    from upstream_source import verify_solvgnn
    commit = verify_solvgnn(official)
    if commit != EXPECTED_COMMIT:
        raise RuntimeError(f"unexpected SolvGNN commit: {commit}")
    run_dir = root / "runs/audits" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "official_commit": commit,
        "device": "cpu",
        "gpu_visible": False,
        "cpu_affinity_count": affinity,
        "official_source_modified": False,
        "formal_partial_charge_mode": "formal_charge",
        "timeout_probe_seconds": args.sleep_seconds,
    }
    atomic_json(run_dir / "run_config.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    if args.sleep_seconds:
        time.sleep(args.sleep_seconds)

    import numpy as np
    import torch
    from rdkit import Chem

    shim_state = install_import_shims()
    sys.path.insert(0, str(official))
    import dgl
    import rdkit
    from gnn.data.dataloader import DataLoaderSolvation
    from gnn.data.dataset import SolvationDataset
    from gnn.data.featurizer import (
        BondAsNodeFeaturizerFull,
        SolventAtomFeaturizer,
        SolventGlobalFeaturizer,
    )
    from gnn.data.grapher import HeteroMoleculeGraph
    from gnn.model.gated_solv_network import InteractionMap

    def grapher() -> HeteroMoleculeGraph:
        return HeteroMoleculeGraph(
            SolventAtomFeaturizer(partial_charges=None),
            BondAsNodeFeaturizerFull(length_featurizer=None, dative=False),
            SolventGlobalFeaturizer(
                dielectric_constant=None, mol_volume=False, mol_refract=False
            ),
            self_loop=True,
        )

    def named_molecule(smiles: str, name: str):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        molecule.SetProp("_Name", name)
        return molecule

    molecules = [
        (named_molecule("CCO", "ethanol"), named_molecule("O", "water")),
        (
            named_molecule("c1ccccc1", "benzene"),
            named_molecule("CCO", "ethanol_solvent"),
        ),
    ]
    dataset = SolvationDataset(
        solute_grapher=grapher(),
        solvent_grapher=grapher(),
        molecules=molecules,
        labels=np.asarray([-5.0, -3.0], dtype=np.float32),
        feature_transformer=False,
        label_transformer=False,
    )
    marker = run_dir / "fault_after_dataset_seen.txt"
    if args.fault_after_dataset and not marker.exists():
        marker.write_text("exit_code=42\n", encoding="utf-8")
        raise SystemExit(42)
    loader = DataLoaderSolvation(dataset, batch_size=2, shuffle=False)
    solute_graph, solvent_graph, labels = next(iter(loader))
    model = InteractionMap(
        solute_in_feats=dataset.feature_sizes[0],
        solvent_in_feats=dataset.feature_sizes[1],
        embedding_size=8,
        gated_num_layers=2,
        gated_hidden_size=[16, 16],
        gated_num_fc_layers=2,
        gated_graph_norm=False,
        gated_batch_norm=False,
        gated_activation="LeakyReLU",
        gated_residual=True,
        gated_dropout=0.0,
        num_lstm_iters=2,
        num_lstm_layers=1,
        set2set_ntypes_direct=["global"],
        fc_num_layers=2,
        fc_hidden_size=[16, 8],
        fc_batch_norm=False,
        fc_activation="LeakyReLU",
        fc_dropout=0.0,
        outdim=1,
        conv="GatedGCNConv",
    )
    solute_features = {
        node: solute_graph.nodes[node].data["feat"] for node in solute_graph.ntypes
    }
    solvent_features = {
        node: solvent_graph.nodes[node].data["feat"] for node in solvent_graph.ntypes
    }
    prediction = model(
        solute_graph,
        solvent_graph,
        solute_features,
        solvent_features,
        labels["solute_norm_atom"],
        labels["solute_norm_bond"],
        labels["solvent_norm_atom"],
        labels["solvent_norm_bond"],
    ).view(-1)
    loss = torch.nn.functional.mse_loss(prediction, labels["value"].view(-1))
    loss.backward()
    if prediction.shape != (2,) or not torch.isfinite(prediction).all():
        raise RuntimeError("invalid SolvGNN forward output")
    shim_state["hardcoded_cuda_graph_transfer_neutralized"] = not torch.cuda.is_available()
    result = {
        **config,
        **shim_state,
        "status": "complete",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "dgl": dgl.__version__,
        "rdkit": rdkit.__version__,
        "rows": len(dataset),
        "prediction_shape": list(prediction.shape),
        "finite_loss": bool(torch.isfinite(loss)),
        "backward_completed": True,
    }
    atomic_json(run_dir / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

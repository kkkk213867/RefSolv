from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "8")

import numpy as np
import pandas as pd
from rdkit import Chem


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "65a4d677fd58efbec00457772dcc9c1e3ec011daf42eae87f1ca219fbdc11467"
WEIGHT = Path(os.environ.get("REFSOLV_UNIMOL2_WEIGHTS", str(EXPECTED_ROOT / "assets/unimol2/modelzoo/84M/checkpoint.pt")))
WEIGHT_SHA256 = "5b9241630f1cf0b173fb06d1e76096e5daf5f91c3e51b066ba69524dafe60e35"
WIDTH = 768


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def canonical(value: str) -> str:
    molecule = Chem.MolFromSmiles(str(value))
    if molecule is None:
        raise ValueError(f"invalid SMILES: {value}")
    return Chem.MolToSmiles(molecule, canonical=True)


def encode_resilient(model: object, smiles: list[str]) -> tuple[np.ndarray, list[int]]:
    try:
        raw = model.get_repr(smiles, return_atomic_reprs=False)
        values = raw["cls_repr"] if isinstance(raw, dict) else raw
        array = np.asarray(values, dtype=np.float32)
        if array.shape != (len(smiles), WIDTH) or not np.isfinite(array).all():
            raise RuntimeError(f"invalid representation block: {array.shape}")
        return array, []
    except Exception:
        if len(smiles) == 1:
            return np.zeros((1, WIDTH), dtype=np.float32), [0]
        middle = len(smiles) // 2
        left, left_failed = encode_resilient(model, smiles[:middle])
        right, right_failed = encode_resilient(model, smiles[middle:])
        return np.concatenate((left, right), axis=0), left_failed + [
            middle + value for value in right_failed
        ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--memory-fraction", type=float, default=0.25)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-chunks", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)

    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if args.gpu < 0:
        raise SystemExit("GPU index must be nonnegative")
    if not 1 <= args.batch_size <= 32 or not 8 <= args.chunk_size <= 256:
        raise SystemExit("unsafe batch/chunk request")
    if not 0.05 <= args.memory_fraction <= 0.35:
        raise SystemExit("memory fraction must be in [0.05, 0.35]")
    source = root / "data/raw/mnsol.csv"
    if sha256(source) != SOURCE_SHA256 or sha256(WEIGHT) != WEIGHT_SHA256:
        raise SystemExit("locked source or UniMol2 weight changed")

    # This phase deliberately never requests the target column.
    frame = pd.read_csv(source, usecols=["SMILES1", "SMILES2"])
    molecules = list(
        dict.fromkeys(
            [canonical(value) for value in frame["SMILES1"].astype(str)]
            + [canonical(value) for value in frame["SMILES2"].astype(str)]
        )
    )
    run_dir = root / "runs/mnsol_unimol2_foundation" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "dataset": "MNSol",
        "source_sha256": SOURCE_SHA256,
        "weight_sha256": WEIGHT_SHA256,
        "target_columns_loaded": [],
        "unique_molecules": len(molecules),
        "gpu_physical": args.gpu,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "memory_fraction": args.memory_fraction,
        "threads": 8,
    }
    config_path = run_dir / "extract_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        clean = lambda value: {k: v for k, v in value.items() if k != "status"}
        if clean(previous) != clean(config):
            raise SystemExit("Refusing extraction configuration change")
    else:
        atomic_json(config_path, config)
    atomic_json(run_dir / "extract_manifest.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return

    output_path = run_dir / "embeddings.npz"
    metrics_path = run_dir / "extract_metrics.json"
    if output_path.exists() and metrics_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result["embedding_sha256"] != sha256(output_path):
            raise RuntimeError("completed embedding hash mismatch")
        atomic_json(
            run_dir / "extract_state.json",
            {
                "status": "complete",
                "completed": result["unique_molecules"],
                "total": result["unique_molecules"],
                "embedding_sha256": result["embedding_sha256"],
            },
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    from gpu_safety import preflight
    preflight(args.gpu, args.gpu_uuid, minimum_free_mib=12000)
    os.environ["UNIMOL_WEIGHT_DIR"] = str(WEIGHT.parents[2])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HOME"] = str(run_dir / "home")
    os.environ["XDG_CACHE_HOME"] = str(run_dir / "cache")
    os.environ["HF_HOME"] = str(run_dir / "cache/huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from unimol_tools import UniMolRepr

    torch.set_num_threads(8)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one isolated CUDA device")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device=0)
    model = UniMolRepr(
        data_type="molecule",
        batch_size=args.batch_size,
        remove_hs=False,
        model_name="unimolv2",
        model_size="84m",
        use_cuda=True,
        use_ddp=False,
        use_gpu="all",
    )

    progress_path = run_dir / "embedding_progress.npz"
    completed = 0
    embeddings = np.zeros((len(molecules), WIDTH), dtype=np.float32)
    failed: list[int] = []
    if progress_path.exists():
        progress = np.load(progress_path, allow_pickle=False)
        if not np.array_equal(progress["smiles"].astype(str), np.asarray(molecules)):
            raise RuntimeError("embedding cohort changed")
        completed = int(progress["completed"].item())
        embeddings = progress["embeddings"].astype(np.float32)
        failed = progress["failed"].astype(int).tolist()
    chunks_this_call = 0
    for start in range(completed, len(molecules), args.chunk_size):
        stop = min(start + args.chunk_size, len(molecules))
        block, block_failed = encode_resilient(model, molecules[start:stop])
        embeddings[start:stop] = block
        failed.extend(start + value for value in block_failed)
        failed = sorted(set(failed))
        completed = stop
        chunks_this_call += 1
        atomic_npz(
            progress_path,
            smiles=np.asarray(molecules),
            embeddings=embeddings,
            completed=np.asarray(completed),
            failed=np.asarray(failed, dtype=np.int64),
        )
        atomic_json(
            run_dir / "extract_state.json",
            {
                "status": "running",
                "completed": completed,
                "total": len(molecules),
                "checkpoint_sha256": sha256(progress_path),
            },
        )
        marker = run_dir / "injected_extraction_failure_seen.txt"
        if (
            args.fault_after_chunks is not None
            and chunks_this_call >= args.fault_after_chunks
            and not marker.exists()
        ):
            marker.write_text(
                f"checkpoint_sha256={sha256(progress_path)}\n", encoding="utf-8"
            )
            raise SystemExit(42)

    if completed != len(molecules) or not np.isfinite(embeddings).all():
        raise RuntimeError("incomplete embeddings")
    atomic_npz(output_path, smiles=np.asarray(molecules), embeddings=embeddings)
    result = {
        **config,
        "status": "complete",
        "failed_molecules": len(failed),
        "embedding_shape": list(embeddings.shape),
        "embedding_sha256": sha256(output_path),
    }
    atomic_json(metrics_path, result)
    atomic_json(run_dir / "extract_manifest.json", result)
    atomic_json(
        run_dir / "extract_state.json",
        {
            "status": "complete",
            "completed": len(molecules),
            "total": len(molecules),
            "embedding_sha256": result["embedding_sha256"],
        },
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

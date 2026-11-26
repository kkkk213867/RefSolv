from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import numpy as np
import pandas as pd
from rdkit import Chem

try:
    import fcntl
except ImportError:  # pragma: no cover - operational runner is POSIX-only
    fcntl = None


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "65a4d677fd58efbec00457772dcc9c1e3ec011daf42eae87f1ca219fbdc11467"
MODEL_RELATIVE = Path("external/models/ChemFM-1B")
MODEL_REVISION = "f99dc2e89726539bb9cf31b2e2b4360650bac6a8"
WEIGHT_SHA256 = "24686705d779db6876acc09c81d64d432262ef8b5dbfccc385212587079ce419"
GPU_PHYSICAL = int(os.environ.get("REFSOLV_GPU_INDEX", "0"))
GPU_UUID = os.environ.get("REFSOLV_GPU_UUID", "")
HIDDEN_DIM = 2048
MAX_LENGTH = 256


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def canonical(value: str) -> str:
    molecule = Chem.MolFromSmiles(str(value))
    if molecule is None:
        raise ValueError(f"invalid SMILES: {value}")
    return Chem.MolToSmiles(molecule, canonical=True)


def model_text(smiles: str) -> str:
    return f"<molstart>{smiles}<eos>"


def gpu_preflight() -> dict[str, object]:
    from gpu_safety import preflight
    if not GPU_UUID:
        raise RuntimeError("Set REFSOLV_GPU_UUID to the explicitly selected device UUID")
    return preflight(GPU_PHYSICAL, GPU_UUID, minimum_free_mib=20000)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--memory-fraction", type=float, default=0.25)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-batches", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)

    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"refusing unexpected repository root: {root}")
    if fcntl is None:
        raise SystemExit("ChemFM extraction requires POSIX file locking")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_PHYSICAL):
        raise SystemExit("CUDA_VISIBLE_DEVICES must isolate REFSOLV_GPU_INDEX")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise SystemExit("offline Hugging Face mode is required")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "2":
            raise SystemExit(f"{variable} must equal 2")
    runtime_home = Path(os.environ.get("HOME", "")).resolve()
    if runtime_home != root and root not in runtime_home.parents:
        raise SystemExit("HOME must be redirected inside the repository")
    if not 1 <= args.batch_size <= 32 or not 0.10 <= args.memory_fraction <= 0.30:
        raise SystemExit("unsafe batch size or memory fraction")
    source = root / "data/raw/mnsol.csv"
    weight = root / MODEL_RELATIVE / "model.safetensors"
    fetch_path = root / "runs/assets/chemfm_1b/fetch_state.json"
    if sha256(source) != SOURCE_SHA256 or sha256(weight) != WEIGHT_SHA256:
        raise SystemExit("locked source or ChemFM weight changed")
    fetch = json.loads(fetch_path.read_text(encoding="utf-8"))
    if fetch.get("status") != "complete" or fetch.get("metadata", {}).get("revision") != MODEL_REVISION:
        raise SystemExit("ChemFM fetch state changed")

    frame = pd.read_csv(source, usecols=["SMILES1", "SMILES2"])
    molecules = list(dict.fromkeys(
        [canonical(value) for value in frame["SMILES1"].astype(str)]
        + [canonical(value) for value in frame["SMILES2"].astype(str)]
    ))
    run_dir = root / "runs/mnsol_chemfm_foundation" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "source_sha256": SOURCE_SHA256,
        "model_revision": MODEL_REVISION,
        "weight_sha256": WEIGHT_SHA256,
        "target_columns_loaded": [],
        "unique_molecules": len(molecules),
        "pools": ["last_nonpad", "masked_mean"],
        "hidden_dim": HIDDEN_DIM,
        "batch_size": args.batch_size,
        "max_length": MAX_LENGTH,
        "memory_fraction": args.memory_fraction,
        "gpu_physical": GPU_PHYSICAL,
        "gpu_uuid": GPU_UUID,
        "threads": 2,
    }
    config_path = run_dir / "extract_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        clean = lambda value: {key: item for key, item in value.items() if key != "status"}
        if clean(previous) != clean(config):
            raise SystemExit("refusing extraction configuration change")
    else:
        atomic_json(config_path, config)
    preflight = gpu_preflight()
    if args.audit_only:
        print(json.dumps({**config, "preflight": preflight}, indent=2, sort_keys=True))
        return

    output_path = run_dir / "embeddings.npz"
    metrics_path = run_dir / "extract_metrics.json"
    state_path = run_dir / "extract_state.json"
    if output_path.exists() and metrics_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result["embedding_sha256"] != sha256(output_path):
            raise RuntimeError("completed embedding hash mismatch")
        atomic_json(state_path, {"status": "complete", "completed": len(molecules), "total": len(molecules), "embedding_sha256": result["embedding_sha256"]})
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = root / f".locks/chemfm_gpu{GPU_PHYSICAL}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("ChemFM selected-device lock is already held") from error
        lock.write(str(os.getpid()))
        lock.flush()

        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
        model_dir = root / MODEL_RELATIVE
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(
            model_dir, local_files_only=True, low_cpu_mem_usage=True, torch_dtype=torch.float16
        ).to("cuda:0")
        model.config.use_cache = False
        model.eval()

        progress_path = run_dir / "embedding_progress.npz"
        completed = 0
        last = np.zeros((len(molecules), HIDDEN_DIM), dtype=np.float16)
        mean = np.zeros((len(molecules), HIDDEN_DIM), dtype=np.float16)
        if progress_path.exists():
            progress = np.load(progress_path, allow_pickle=False)
            if not np.array_equal(progress["smiles"].astype(str), np.asarray(molecules)):
                raise RuntimeError("embedding cohort changed")
            completed = int(progress["completed"].item())
            last = progress["last_nonpad"].astype(np.float16)
            mean = progress["masked_mean"].astype(np.float16)
        batches_this_call = 0
        max_token_length = 0
        truncated_count = 0
        for start in range(completed, len(molecules), args.batch_size):
            stop = min(start + args.batch_size, len(molecules))
            texts = [model_text(value) for value in molecules[start:stop]]
            lengths = tokenizer(texts, add_special_tokens=False)["input_ids"]
            max_token_length = max(max_token_length, max(map(len, lengths)))
            truncated_count += sum(len(value) > MAX_LENGTH for value in lengths)
            batch = tokenizer(texts, add_special_tokens=False, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                hidden = model(**batch, use_cache=False).last_hidden_state
                mask = batch["attention_mask"]
                last_index = mask.sum(dim=1) - 1
                last_batch = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_index]
                mean_batch = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            last[start:stop] = last_batch.cpu().numpy().astype(np.float16)
            mean[start:stop] = mean_batch.cpu().numpy().astype(np.float16)
            completed = stop
            batches_this_call += 1
            atomic_npz(progress_path, smiles=np.asarray(molecules), last_nonpad=last, masked_mean=mean, completed=np.asarray(completed))
            atomic_json(state_path, {"status": "running", "completed": completed, "total": len(molecules), "checkpoint_sha256": sha256(progress_path)})
            marker = run_dir / "injected_extraction_failure_seen.txt"
            if args.fault_after_batches is not None and batches_this_call >= args.fault_after_batches and not marker.exists():
                marker.write_text(f"checkpoint_sha256={sha256(progress_path)}\n", encoding="utf-8")
                raise SystemExit(42)

        if not np.isfinite(last).all() or not np.isfinite(mean).all():
            raise RuntimeError("non-finite ChemFM representations")
        atomic_npz(output_path, smiles=np.asarray(molecules), last_nonpad=last, masked_mean=mean)
        result = {
            **config,
            "status": "complete",
            "embedding_sha256": sha256(output_path),
            "embedding_shape_per_pool": [len(molecules), HIDDEN_DIM],
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "max_token_length_last_call": max_token_length,
            "truncated_count_last_call": truncated_count,
            "preflight": preflight,
        }
        atomic_json(metrics_path, result)
        atomic_json(run_dir / "extract_manifest.json", result)
        atomic_json(state_path, {"status": "complete", "completed": len(molecules), "total": len(molecules), "embedding_sha256": result["embedding_sha256"]})
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_helpers import CHEMPROP, checkpoint_under
from tool_helpers import CHEMELEON_MD5, CHEMELEON_SOURCE, file_md5
from core_features import (
    EXPECTED_ROOT,
    SOURCE_SHA256,
    atomic_csv,
    atomic_json,
    canonical,
    group_random_split,
    regression_metrics,
    sha256,
)


def train_command(
    combined_path: Path,
    output: Path,
    epochs: int,
    seed: int,
    checkpoint: Path | None = None,
    foundation: str = "scratch",
) -> list[str]:
    structure_arguments = ["-s", "mixture"] if foundation == "chemeleon" else ["-s", "solute", "solvent"]
    hidden_dim = "600" if foundation == "chemeleon" else "384"
    command = [
        str(CHEMPROP), "train", "-i", str(combined_path), "--splits-column", "split", "-o", str(output),
        *structure_arguments, "--target-columns", "target", "-t", "regression", "-l", "mse",
        "--metrics", "rmse", "--multi-hot-atom-featurizer-mode", "V2", "--message-hidden-dim", hidden_dim,
        "--depth", "4", "--dropout", "0.1", "--ffn-hidden-dim", hidden_dim, "--ffn-num-layers", "2",
        "--epochs", str(epochs), "--warmup-epochs", "0", "--patience", "8", "--batch-size", "64",
        "--num-workers", "0", "--pytorch-seed", str(seed), "--accelerator", "cpu", "--devices", "1", "-q",
    ]
    if checkpoint is not None:
        command.extend(["--checkpoint", str(checkpoint)])
    elif foundation == "chemeleon":
        command.extend(["--from-foundation", "CheMeleon"])
    return command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--foundation", choices=["scratch", "chemeleon"], default="scratch")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-stage1", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 2 <= args.epochs <= 50:
        raise SystemExit("invalid bounded resource request")
    source = root / "data/raw/mnsol.csv"
    if sha256(source) != SOURCE_SHA256 or not CHEMPROP.is_file():
        raise SystemExit("missing or hash-mismatched source/tool")
    foundation_checkpoint = None
    if args.foundation == "chemeleon":
        if not CHEMELEON_SOURCE.exists() or file_md5(CHEMELEON_SOURCE) != CHEMELEON_MD5:
            raise SystemExit("missing or hash-mismatched cached CheMeleon weights")
        foundation_checkpoint = root / ".home/.chemprop/chemeleon_mp.pt"
        foundation_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if not foundation_checkpoint.exists():
            temporary = foundation_checkpoint.with_suffix(".tmp")
            shutil.copyfile(CHEMELEON_SOURCE, temporary)
            os.replace(temporary, foundation_checkpoint)
        if file_md5(foundation_checkpoint) != CHEMELEON_MD5:
            raise RuntimeError("repository-local CheMeleon checkpoint hash mismatch")
    run_dir = root / "runs/neural_baselines" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "model": ("CheMeleon-pretrained disconnected-mixture D-MPNN" if args.foundation == "chemeleon" else "Chemprop two-component D-MPNN"),
        "source_sha256": SOURCE_SHA256, "seed": args.seed, "threads": args.threads, "epochs": args.epochs,
        "device": "cpu", "gpu_visible": False, "protocol": "MNSol unseen-solvent 8:1:1; test labels absent from training command",
    }
    if args.foundation == "chemeleon":
        config.update({"foundation": "CheMeleon", "foundation_md5": CHEMELEON_MD5, "mixture_encoding": "canonical_solute.canonical_solvent"})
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
    metrics_path = run_dir / "metrics.json"
    prediction_path = run_dir / "predictions.csv"
    if metrics_path.exists() and prediction_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result.get("prediction_sha256") != sha256(prediction_path):
            raise RuntimeError("completed prediction hash mismatch")
        atomic_json(run_dir / "manifest.json", result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    raw = pd.read_csv(source, usecols=["SMILES1", "SMILES2", "DeltaGsolv"])
    raw["solute"] = raw["SMILES1"].map(canonical)
    raw["solvent"] = raw["SMILES2"].map(canonical)
    raw["target"] = pd.to_numeric(raw["DeltaGsolv"], errors="coerce")
    raw = raw.dropna(subset=["solute", "solvent", "target"]).reset_index(drop=True)
    raw["mixture"] = raw["solute"] + "." + raw["solvent"]
    labels = group_random_split(raw["solvent"].tolist(), args.seed)
    indices = np.arange(len(raw), dtype=int)
    train_idx, valid_idx, test_idx = (indices[labels == split] for split in ("train", "val", "test"))
    split_dir = run_dir / "splits"
    train_path = split_dir / "train.csv"
    valid_path = split_dir / "valid.csv"
    combined_path = split_dir / "combined.csv"
    query_path = split_dir / "query_infer.csv"
    structure_columns = ["mixture"] if args.foundation == "chemeleon" else ["solute", "solvent"]
    model_columns = [*structure_columns, "target"]
    atomic_csv(train_path, raw.loc[train_idx, model_columns])
    atomic_csv(valid_path, raw.loc[valid_idx, model_columns])
    combined = raw.loc[np.concatenate([train_idx, valid_idx]), model_columns].copy()
    combined["split"] = ["train"] * len(train_idx) + ["val"] * len(valid_idx)
    atomic_csv(combined_path, combined)
    atomic_csv(query_path, raw.loc[test_idx, structure_columns])
    atomic_json(split_dir / "manifest.json", {
        "train_rows": len(train_idx), "valid_rows": len(valid_idx), "test_rows": len(test_idx),
        "test_labels_written_to_training_files": False,
    })
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads), "MPLCONFIGDIR": str(root / ".cache/matplotlib"),
        "XDG_CACHE_HOME": str(root / ".cache"), "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    })
    if args.foundation == "chemeleon":
        environment["HOME"] = str(root / ".home")
    stage1_dir = run_dir / "stage1_epoch"
    pointer = run_dir / "stage1_checkpoint.txt"
    if not pointer.exists():
        subprocess.run(train_command(combined_path, stage1_dir, 1, args.seed, foundation=args.foundation), check=True, env=environment)
        checkpoint = checkpoint_under(stage1_dir)
        pointer.write_text(str(checkpoint) + "\n", encoding="utf-8")
    else:
        checkpoint = Path(pointer.read_text(encoding="utf-8").strip())
    if not checkpoint.exists():
        raise RuntimeError("missing stage-one checkpoint")
    marker = run_dir / "injected_training_failure_seen.txt"
    if args.fault_after_stage1 and not marker.exists():
        marker.write_text(f"checkpoint={checkpoint}\n", encoding="utf-8")
        raise SystemExit(42)
    main_dir = run_dir / "main_training"
    if not main_dir.exists():
        subprocess.run(train_command(combined_path, main_dir, args.epochs, args.seed, checkpoint, args.foundation), check=True, env=environment)
    best_checkpoint = checkpoint_under(main_dir)
    raw_prediction_path = run_dir / "predictions_raw.csv"
    if not raw_prediction_path.exists():
        subprocess.run([
            str(CHEMPROP), "predict", "-i", str(query_path), "-o", str(raw_prediction_path),
            "-s", *structure_columns, "--model-paths", str(best_checkpoint), "--batch-size", "64",
            "--num-workers", "0", "--accelerator", "cpu", "--devices", "1", "-q",
        ], check=True, env=environment)
    predicted = pd.read_csv(raw_prediction_path)
    # Chemprop may echo input columns; prefer its explicit prediction column.
    column = "pred_0" if "pred_0" in predicted else "target"
    prediction = predicted[column].to_numpy(dtype=float)
    anchor_path = root / f"runs/ood/mnsol_anchor_ood_confirm_v2/seed_{args.seed}/predictions.csv"
    anchor = pd.read_csv(anchor_path)
    if not np.array_equal(anchor["row_index"].to_numpy(dtype=int), test_idx):
        raise RuntimeError("anchor rows do not match Chemprop split")
    eligible = anchor["eligible"].astype(bool).to_numpy()
    target = raw.loc[test_idx, "target"].to_numpy(dtype=float)
    chemprop_metrics = regression_metrics(target[eligible], prediction[eligible])
    anchor_metrics = regression_metrics(target[eligible], anchor["anchor_prediction"].to_numpy(dtype=float)[eligible])
    gain = (chemprop_metrics["rmse"] - anchor_metrics["rmse"]) / chemprop_metrics["rmse"]
    atomic_csv(prediction_path, pd.DataFrame({
        "row_index": test_idx, "target": target, "eligible": eligible,
        "chemprop_prediction": prediction, "anchor_prediction": anchor["anchor_prediction"].to_numpy(dtype=float),
    }))
    result = {
        **config, "status": "complete", "eligible_test_rows": int(eligible.sum()), "coverage": float(eligible.mean()),
        "chemprop_metrics_same_rows": chemprop_metrics, "anchor_metrics_same_rows": anchor_metrics,
        "relative_anchor_rmse_improvement": float(gain), "anchor_large_gain_gate_passed": bool(gain >= 0.1),
        "best_checkpoint": str(best_checkpoint), "prediction_sha256": sha256(prediction_path),
    }
    atomic_json(metrics_path, result)
    atomic_json(run_dir / "manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

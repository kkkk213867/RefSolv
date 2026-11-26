from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_solvatum_features import TARGETS as TARGET_SOLVENTS
from core_features import molecule_features
from solvatum_controls import AGGREGATION, TARGETS, atomic_csv, atomic_json, sha256


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FROZEN_SHA256 = "b374de78371179ecad0e276b20b490dd11fad7e258e6ca8d5b237e871927aa22"
SEEDS = (11, 22, 33, 44, 55)
METHODS = ("anchordelta", "direct_condition", "solvmate_adapted", "analytic_transport")


def tree(seed: int, threads: int, trees: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=trees,
        max_features=0.7,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=threads,
    )


def aggregate(rows: np.ndarray, values: np.ndarray, size: int, method: str) -> np.ndarray:
    output = np.full(size, np.nan, dtype=np.float64)
    for row in np.unique(rows):
        selected = values[rows == row]
        output[row] = float(np.median(selected) if method == "median" else np.mean(selected))
    return output


def pair_features(state: np.lib.npyio.NpzFile, prefix: str, include_anchor: bool) -> np.ndarray:
    values = [state[f"{prefix}_pair_solute_x"], state[f"{prefix}_pair_solvent_x"]]
    if include_anchor:
        values.append(state[f"{prefix}_pair_anchor"])
    return np.column_stack(values).astype(np.float32)


def base_features(solute_x: np.ndarray, solvent_x: np.ndarray) -> np.ndarray:
    return np.column_stack([solute_x, solvent_x]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="same_information_solvatum_v1")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-targets", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 50 <= args.trees <= 500:
        raise SystemExit("invalid bounded resource request")
    affinity_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if not args.audit_only and (affinity_count is None or affinity_count > 16):
        raise SystemExit(f"CPU affinity is not safely bounded: {affinity_count}")
    source_dir = root / "runs/external_holdout/solvatum_multitarget_frozen_v1"
    frozen_path = source_dir / "frozen_external_predictions.csv"
    from frozen_reference import verify_frozen
    if not verify_frozen(root, frozen_path, "external_holdout/solvatum_multitarget_frozen_v1/frozen_external_predictions.csv.gz", EXPECTED_FROZEN_SHA256):
        raise RuntimeError("frozen Solv@TUM artifact changed")
    run_dir = root / "runs/same_information_controls/solvatum" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "dataset": "Solv@TUM fixed three targets",
        "threads": args.threads,
        "trees": args.trees,
        "cpu_affinity_count": affinity_count,
        "device": "cpu",
        "gpu_visible": False,
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "frozen_reference_sha256": sha256(frozen_path),
        "protocol": "identical external rows and anchor records; ExtraTrees with identical budget; prediction frozen before label join",
        "solvmate_label": "task adaptation to free-energy regression, not reproduction of the original solubility ranking metric",
        "external_target_values_read_during_prediction": False,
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

    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(args.threads),
            "MKL_NUM_THREADS": str(args.threads),
            "OPENBLAS_NUM_THREADS": str(args.threads),
        }
    )
    frozen = pd.read_csv(frozen_path)
    outputs: list[pd.DataFrame] = []
    completed = 0
    for target in TARGETS:
        checkpoint = run_dir / f"predictions_{target}.csv"
        if checkpoint.exists():
            outputs.append(pd.read_csv(checkpoint))
            completed += 1
            continue
        state = np.load(source_dir / target / "features.npz")
        pair_index = state["train_pair_index"].astype(int)
        ext_pair_index = state["ext_pair_index"].astype(int)
        train_y = state["train_y"].astype(np.float64)
        anchor_y = state["train_pair_anchor"].astype(np.float64)
        ext_anchor = state["ext_pair_anchor"].astype(np.float64)
        weights = state["train_pair_weight"].astype(np.float64)
        full_train = pair_features(state, "train", True)
        structural_train = pair_features(state, "train", False)
        full_ext = pair_features(state, "ext", True)
        structural_ext = pair_features(state, "ext", False)
        target_solvent = TARGET_SOLVENTS[target]
        target_solvent_x = molecule_features([target_solvent], 128)[0]
        target_train_solvent_x = np.repeat(target_solvent_x[None, :], len(train_y), axis=0)
        target_ext_solvent_x = np.repeat(
            target_solvent_x[None, :], len(state["external_x"]), axis=0
        )
        global_train_x = np.row_stack(
            [
                base_features(state["train_x"], target_train_solvent_x),
                base_features(state["train_pair_solute_x"], state["train_pair_solvent_x"]),
            ]
        )
        global_train_y = np.concatenate([train_y, anchor_y])
        metadata = frozen.loc[frozen["target"] == target, [
            "target", "external_id", "solute", "record_name",
            "anchor_measurements", "distinct_anchor_solvents",
        ]].reset_index(drop=True)
        if len(metadata) != len(state["external_x"]):
            raise RuntimeError(f"row mismatch for {target}")
        members = {method: [] for method in METHODS}
        for seed in SEEDS:
            delta_model = tree(seed + 1000, args.threads, args.trees)
            direct_model = tree(seed + 2000, args.threads, args.trees)
            solvmate_model = tree(seed + 3000, args.threads, args.trees)
            base_model = tree(seed + 4000, args.threads, args.trees)
            delta_model.fit(full_train, train_y[pair_index] - anchor_y, sample_weight=weights)
            direct_model.fit(full_train, train_y[pair_index], sample_weight=weights)
            solvmate_model.fit(
                structural_train, train_y[pair_index] - anchor_y, sample_weight=weights
            )
            base_model.fit(global_train_x, global_train_y)
            delta_pair = ext_anchor + delta_model.predict(full_ext)
            direct_pair = direct_model.predict(full_ext)
            solvmate_pair = ext_anchor + solvmate_model.predict(structural_ext)
            base_target = base_model.predict(
                base_features(state["external_x"], target_ext_solvent_x)
            )
            base_anchor = base_model.predict(
                base_features(state["ext_pair_solute_x"], state["ext_pair_solvent_x"])
            )
            analytic_pair = base_target[ext_pair_index] + ext_anchor - base_anchor
            for method, pair_prediction in (
                ("anchordelta", delta_pair),
                ("direct_condition", direct_pair),
                ("solvmate_adapted", solvmate_pair),
                ("analytic_transport", analytic_pair),
            ):
                members[method].append(
                    aggregate(
                        ext_pair_index,
                        np.asarray(pair_prediction, dtype=np.float64),
                        len(metadata),
                        AGGREGATION[target],
                    )
                )
        rows = []
        for method in METHODS:
            frame = metadata.copy()
            frame["method"] = method
            for seed, prediction in zip(SEEDS, members[method]):
                frame[f"seed_{seed}"] = prediction
            frame["ensemble_prediction"] = np.column_stack(members[method]).mean(axis=1)
            rows.append(frame)
        target_output = pd.concat(rows, ignore_index=True)
        atomic_csv(checkpoint, target_output)
        outputs.append(target_output)
        completed += 1
        atomic_json(
            run_dir / "state.json",
            {"status": "running", "completed_targets": completed, "last_target": target},
        )
        marker = run_dir / "injected_target_failure_seen.txt"
        if (
            args.fault_after_targets is not None
            and completed >= args.fault_after_targets
            and not marker.exists()
        ):
            marker.write_text(f"target={target}\n", encoding="utf-8")
            raise SystemExit(42)
    prediction_path = run_dir / "frozen_predictions.csv"
    atomic_csv(prediction_path, pd.concat(outputs, ignore_index=True))
    result = {
        **config,
        "status": "frozen_complete",
        "prediction_sha256": sha256(prediction_path),
    }
    atomic_json(run_dir / "frozen_config.json", result)
    atomic_json(run_dir / "manifest.json", result)
    atomic_json(run_dir / "state.json", {"status": "frozen_complete", "completed_targets": 3})
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

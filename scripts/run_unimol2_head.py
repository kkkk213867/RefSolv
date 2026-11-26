from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "8")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_baselines import SOURCE_SHA256, load_frame
from core_features import atomic_csv, atomic_json, catboost, group_random_split, regression_metrics, sha256


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (47, 71, 97, 113, 131)
FAIR_TAG = {seed: f"mnsol_seed{seed}_v1" for seed in SEEDS}


def build_views(
    solute: np.ndarray,
    solvent: np.ndarray,
    rdkit: np.ndarray,
) -> dict[str, np.ndarray]:
    concat = np.column_stack((solute, solvent)).astype(np.float32)
    relational = np.column_stack(
        (solute, solvent, np.abs(solute - solvent), solute * solvent)
    ).astype(np.float32)
    return {
        "unimol_concat": concat,
        "unimol_relational": relational,
        "unimol_hybrid": np.column_stack((relational, rdkit)).astype(np.float32),
    }


def choose_validation(
    target: np.ndarray, predictions: dict[str, np.ndarray]
) -> tuple[str, dict[str, float]]:
    scores = {
        name: regression_metrics(target, prediction)["rmse"]
        for name, prediction in predictions.items()
    }
    selected = min(scores, key=lambda name: (scores[name], name))
    return selected, scores


def fit_candidates(
    views: dict[str, np.ndarray],
    target: np.ndarray,
    train_idx: np.ndarray,
    query_idx: np.ndarray,
    seed: int,
    threads: int,
    iterations: int,
) -> dict[str, np.ndarray]:
    definitions = {
        "unimol_concat_catboost": ("unimol_concat", "catboost"),
        "unimol_relational_catboost": ("unimol_relational", "catboost"),
        "unimol_relational_extra_trees": ("unimol_relational", "extra_trees"),
        "unimol_hybrid_catboost": ("unimol_hybrid", "catboost"),
    }
    predictions: dict[str, np.ndarray] = {}
    for offset, (name, (view_name, family)) in enumerate(definitions.items()):
        if family == "catboost":
            model = catboost(seed * 100 + offset, threads, iterations, depth=6)
        else:
            model = ExtraTreesRegressor(
                n_estimators=300,
                max_features=0.7,
                min_samples_leaf=1,
                random_state=seed * 100 + offset,
                n_jobs=threads,
            )
        model.fit(views[view_name][train_idx], target[train_idx])
        predictions[name] = np.asarray(
            model.predict(views[view_name][query_idx]), dtype=np.float64
        )
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--embedding-run-tag", required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-seeds", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)

    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1 <= args.threads <= 16 or not 50 <= args.iterations <= 600:
        raise SystemExit("unsafe resource request")
    source = root / "data/raw/mnsol.csv"
    if sha256(source) != SOURCE_SHA256:
        raise SystemExit("MNSol source hash mismatch")
    embedding_path = (
        root
        / "runs/mnsol_unimol2_foundation"
        / args.embedding_run_tag
        / "embeddings.npz"
    )
    extraction_metrics = embedding_path.with_name("extract_metrics.json")
    if not embedding_path.is_file() or not extraction_metrics.is_file():
        raise SystemExit("completed embeddings are required")
    extraction = json.loads(extraction_metrics.read_text(encoding="utf-8"))
    if extraction.get("embedding_sha256") != sha256(embedding_path):
        raise SystemExit("embedding hash mismatch")
    fair_paths = {
        seed: root / "runs/fair_anchor_baselines" / FAIR_TAG[seed] / "predictions.csv"
        for seed in SEEDS
    }
    if any(not path.is_file() for path in fair_paths.values()):
        raise SystemExit("missing frozen fair-anchor predictions")

    run_dir = root / "runs/mnsol_unimol2_baseline" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "dataset": "MNSol",
        "source_sha256": SOURCE_SHA256,
        "embedding_sha256": sha256(embedding_path),
        "seeds": list(SEEDS),
        "threads": args.threads,
        "iterations": args.iterations,
        "device": "cpu",
        "gpu_visible": False,
        "selection": "PCA and head fit on train; candidate selected on validation solvents only",
        "comparison": "same eligible rows as frozen k_all_extra_trees_delta",
    }
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        clean = lambda value: {k: v for k, v in value.items() if k != "status"}
        if clean(previous) != clean(config):
            raise SystemExit("Refusing benchmark configuration change")
    else:
        atomic_json(config_path, config)
    atomic_json(run_dir / "manifest.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return

    output_path = run_dir / "predictions.csv"
    metrics_path = run_dir / "metrics.json"
    if output_path.exists() and metrics_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result["prediction_sha256"] != sha256(output_path):
            raise RuntimeError("completed prediction hash mismatch")
        atomic_json(
            run_dir / "state.json",
            {
                "status": "complete",
                "completed_seeds": result["seeds"],
                "records": result["per_seed"],
                "prediction_sha256": result["prediction_sha256"],
            },
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    loaded = np.load(embedding_path, allow_pickle=False)
    embedding_smiles = loaded["smiles"].astype(str)
    embeddings = loaded["embeddings"].astype(np.float32)
    mapping = {value: index for index, value in enumerate(embedding_smiles)}
    frame, rdkit_x, _ = load_frame(source)
    target_y = frame["target"].to_numpy(dtype=np.float64)
    solute_raw = np.stack([embeddings[mapping[value]] for value in frame["solute"]])
    solvent_raw = np.stack([embeddings[mapping[value]] for value in frame["solvent"]])
    indices = np.arange(len(frame), dtype=int)

    state_path = run_dir / "state.json"
    completed_seeds: list[int] = []
    records: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        completed_seeds = [int(value) for value in state["completed_seeds"]]
        records = state["records"]
        partial = run_dir / "predictions.partial.csv"
        if completed_seeds and partial.exists():
            prediction_frames = [pd.read_csv(partial)]

    seeds_this_call = 0
    for seed in SEEDS:
        if seed in completed_seeds:
            continue
        split = group_random_split(frame["solvent"].tolist(), seed)
        train_idx, valid_idx, test_idx = (
            indices[split == name] for name in ("train", "val", "test")
        )
        train_molecules = np.unique(
            np.concatenate(
                (
                    [mapping[value] for value in frame.loc[train_idx, "solute"]],
                    [mapping[value] for value in frame.loc[train_idx, "solvent"]],
                )
            )
        )
        components = min(64, len(train_molecules) - 1, embeddings.shape[1])
        pca = PCA(n_components=components, svd_solver="randomized", random_state=seed)
        pca.fit(embeddings[train_molecules])
        solute = pca.transform(solute_raw).astype(np.float32)
        solvent = pca.transform(solvent_raw).astype(np.float32)
        views = build_views(solute, solvent, rdkit_x)
        validation_predictions = fit_candidates(
            views, target_y, train_idx, valid_idx, seed, args.threads, args.iterations
        )
        selected, validation_scores = choose_validation(
            target_y[valid_idx], validation_predictions
        )
        fit_idx = indices[split != "test"]
        test_predictions = fit_candidates(
            views, target_y, fit_idx, test_idx, seed + 1000, args.threads, args.iterations
        )
        selected_prediction = test_predictions[selected]
        fair = pd.read_csv(fair_paths[seed]).sort_values("row_index")
        if not np.array_equal(fair["row_index"].to_numpy(dtype=int), test_idx):
            raise RuntimeError(f"fair-anchor row mismatch for seed {seed}")
        anchor = fair["k_all_extra_trees_delta"].to_numpy(dtype=np.float64)
        eligible = np.isfinite(anchor)
        baseline_metrics = regression_metrics(
            target_y[test_idx][eligible], selected_prediction[eligible]
        )
        anchor_metrics = regression_metrics(target_y[test_idx][eligible], anchor[eligible])
        gain = 1.0 - anchor_metrics["rmse"] / baseline_metrics["rmse"]
        records.append(
            {
                "seed": seed,
                "selected_candidate": selected,
                "validation_rmse_by_candidate": validation_scores,
                "baseline_metrics": baseline_metrics,
                "anchor_metrics": anchor_metrics,
                "eligible_rows": int(eligible.sum()),
                "coverage": float(eligible.mean()),
                "anchor_relative_rmse_gain": float(gain),
                "anchor_large_gain_gate_passed": bool(gain >= 0.10),
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "row_index": test_idx,
                    "target": target_y[test_idx],
                    "selected_unimol2": selected_prediction,
                    "anchor": anchor,
                    "eligible": eligible,
                }
            )
        )
        completed_seeds.append(seed)
        partial_output = pd.concat(prediction_frames, ignore_index=True)
        atomic_csv(run_dir / "predictions.partial.csv", partial_output)
        atomic_json(
            state_path,
            {"completed_seeds": completed_seeds, "records": records, "status": "running"},
        )
        seeds_this_call += 1
        marker = run_dir / "injected_seed_failure_seen.txt"
        if (
            args.fault_after_seeds is not None
            and seeds_this_call >= args.fault_after_seeds
            and not marker.exists()
        ):
            marker.write_text(f"state_sha256={sha256(state_path)}\n", encoding="utf-8")
            raise SystemExit(42)

    final_predictions = pd.read_csv(run_dir / "predictions.partial.csv")
    atomic_csv(output_path, final_predictions)
    baseline_rmse = np.asarray(
        [record["baseline_metrics"]["rmse"] for record in records], dtype=float
    )
    anchor_rmse = np.asarray(
        [record["anchor_metrics"]["rmse"] for record in records], dtype=float
    )
    gains = 1.0 - anchor_rmse / baseline_rmse
    result = {
        **config,
        "status": "complete",
        "per_seed": records,
        "unimol2_rmse_mean": float(baseline_rmse.mean()),
        "unimol2_rmse_sample_std": float(baseline_rmse.std(ddof=1)),
        "anchor_rmse_mean": float(anchor_rmse.mean()),
        "anchor_rmse_sample_std": float(anchor_rmse.std(ddof=1)),
        "anchor_relative_gain_mean": float(gains.mean()),
        "anchor_relative_gain_sample_std": float(gains.std(ddof=1)),
        "anchor_seed_wins": int(np.sum(anchor_rmse < baseline_rmse)),
        "anchor_large_gain_pass_count": int(np.sum(gains >= 0.10)),
        "prediction_sha256": sha256(output_path),
    }
    atomic_json(metrics_path, result)
    atomic_json(run_dir / "manifest.json", result)
    atomic_json(
        state_path,
        {
            "status": "complete",
            "completed_seeds": completed_seeds,
            "records": records,
            "prediction_sha256": result["prediction_sha256"],
        },
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

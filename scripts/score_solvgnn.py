from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (47, 71, 97, 113, 131)


def load_runner(root: Path):
    path = root / "scripts/run_solvgnn.py"
    spec = importlib.util.spec_from_file_location("solvgnn_safe_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load audited SolvGNN runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-template", default="seed{seed}_solvgnn_deterministic_v3")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-graph-build", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT or args.seed not in SEEDS:
        raise SystemExit("refusing unexpected root or seed")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if not args.audit_only and (affinity is None or affinity > args.threads):
        raise SystemExit(f"CPU affinity is not safely bounded: {affinity}")
    run_name = args.run_template.format(seed=args.seed)
    if Path(run_name).name != run_name or "{seed}" in run_name:
        raise SystemExit("invalid run template")
    run_dir = root / "runs/baselines/solvgnn" / run_name
    required = ("metrics.json", "predictions.csv", "final_model.pt")
    missing = [name for name in required if not (run_dir / name).exists()]
    audit = {
        "status": "audit_only" if args.audit_only else "running",
        "seed": args.seed,
        "source_run": str(run_dir.relative_to(root)),
        "required_files_present": not missing,
        "missing": missing,
        "device": "cpu",
        "threads": args.threads,
        "cpu_affinity_count": affinity,
        "pure_analytic_formula": "b_t + aggregate(y_a - b_a)",
        "test_targets_masked_during_graph_inference": True,
    }
    if args.audit_only:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return
    if missing:
        raise SystemExit(f"formal source run is incomplete: {missing}")
    original_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    runner = load_runner(root)
    output_path = run_dir / "predictions_v2.csv"
    metrics_path = run_dir / "metrics_v2.json"
    sealed_path = run_dir / "sealed_predictions_v2.csv"
    if output_path.exists() and metrics_path.exists() and sealed_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if payload["prediction_sha256"] != runner.sha256(output_path):
            raise RuntimeError("v2 prediction hash mismatch")
        if payload["sealed_prediction_sha256"] != runner.sha256(sealed_path):
            raise RuntimeError("v2 sealed prediction hash mismatch")
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    runner.seed_everything(args.seed + 1_000_000)
    source = root / "data/raw/mnsol.csv"
    frame = pd.read_csv(source)
    frame["solute"] = frame["SMILES1"].map(runner.canonical)
    frame["solvent"] = frame["SMILES2"].map(runner.canonical)
    frame["target"] = pd.to_numeric(frame["DeltaGsolv"], errors="raise")
    frame["eps"] = pd.to_numeric(frame["eps"], errors="raise")
    labels = runner.group_random_split(frame["solvent"].tolist(), args.seed)
    indices = np.arange(len(frame), dtype=int)
    train_indices = indices[labels == "train"]
    validation_indices = indices[labels == "val"]
    test_indices = indices[labels == "test"]
    if bool(original_metrics.get("smoke", False)):
        train_indices = train_indices[:128]
        validation_indices = validation_indices[:48]
        test_indices = test_indices[:48]
    fit_indices = np.concatenate([train_indices, validation_indices])
    species = runner.fixed_species(frame, train_indices)
    official = root / "external/solvgnn"
    official_api = runner.load_official(official)
    dataset = runner.build_dataset(frame, species, fit_indices, official_api)
    fault_marker = run_dir / "injected_postprocess_after_graph_build.txt"
    if args.fault_after_graph_build and not fault_marker.exists():
        fault_marker.write_text("exit_code=42\n", encoding="utf-8")
        raise SystemExit(42)

    subset_type = official_api["Subset"]
    fitset = subset_type(dataset, fit_indices)
    testset = subset_type(dataset, test_indices)
    fit_solute_scaler, fit_solvent_scaler = fitset.normalize_features()
    testset.normalize_features(fit_solute_scaler, fit_solvent_scaler)
    label_scaler = fitset.normalize_labels()
    loader_type = official_api["DataLoaderSolvation"]
    fit_loader = loader_type(fitset, batch_size=50, shuffle=False)
    test_loader = loader_type(testset, batch_size=50, shuffle=False)
    model = runner.make_model(dataset, official_api)
    checkpoint = torch.load(run_dir / "final_model.pt", map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    fit_ids, fit_prediction = runner.predict(model, fit_loader, label_scaler)
    test_ids, test_prediction = runner.predict(model, test_loader, label_scaler)
    if not np.array_equal(test_ids, test_indices):
        raise RuntimeError("test row order changed during postprocessing")
    original = pd.read_csv(run_dir / "predictions.csv")
    if not np.array_equal(original["row_index"].to_numpy(dtype=int), test_indices):
        raise RuntimeError("original prediction rows changed")
    if not np.allclose(original["solvgnn"], test_prediction, rtol=0.0, atol=1e-6):
        raise RuntimeError("recomputed SolvGNN predictions do not match sealed run")

    base = np.full(len(frame), np.nan, dtype=np.float64)
    base[fit_ids] = fit_prediction
    base[test_ids] = test_prediction
    aggregation = str(original_metrics["analytic_validation_decision"]["aggregation"])
    analytic_raw, eligible = runner.analytic_predictions(
        frame, test_indices, fit_indices, base, aggregation
    )
    if not np.array_equal(
        original["solvgnn_analytic_eligible"].astype(bool).to_numpy(), eligible
    ):
        raise RuntimeError("analytic eligibility changed")
    pure = test_prediction.copy()
    pure[eligible] = analytic_raw[eligible]
    safeguarded = original["solvgnn_analytic"].to_numpy(dtype=np.float64)
    output = original.rename(
        columns={"solvgnn_analytic": "solvgnn_analytic_safeguarded"}
    )
    insert_at = output.columns.get_loc("solvgnn_analytic_safeguarded")
    output.insert(insert_at, "solvgnn_analytic", pure)
    runner.atomic_csv(output_path, output)
    sealed = pd.DataFrame(
        {
            "row_index": test_indices,
            "solvgnn_analytic_eligible": eligible,
            "solvgnn": test_prediction,
            "solvgnn_analytic": pure,
            "solvgnn_analytic_safeguarded": safeguarded,
        }
    )
    runner.atomic_csv(sealed_path, sealed)
    target = frame.loc[test_indices, "target"].to_numpy(dtype=np.float64)
    comparison = original["comparison_eligible"].astype(bool).to_numpy()
    methods: dict[str, object] = {}
    for name, prediction in (
        ("solvgnn", test_prediction),
        ("solvgnn_analytic", pure),
        ("solvgnn_analytic_safeguarded", safeguarded),
        ("anchordelta", original["anchordelta"].to_numpy(dtype=np.float64)),
    ):
        methods[name] = {
            "full_test": runner.regression_metrics(target, prediction),
            "eligible_test": runner.regression_metrics(
                target[comparison], prediction[comparison]
            ),
        }
    payload = {
        **audit,
        "status": "complete",
        "aggregation_selected_on_validation": aggregation,
        "safeguarded_blend_selected_on_validation": original_metrics[
            "analytic_validation_decision"
        ]["blend"],
        "eligible_rows": int(comparison.sum()),
        "coverage": float(comparison.mean()),
        "methods": methods,
        "source_prediction_sha256": runner.sha256(run_dir / "predictions.csv"),
        "prediction_sha256": runner.sha256(output_path),
        "sealed_prediction_sha256": runner.sha256(sealed_path),
    }
    runner.atomic_json(metrics_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

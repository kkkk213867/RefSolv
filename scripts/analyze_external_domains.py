from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dgsolvdb1_data import DATA_RELATIVE, DATA_SHA256
from core_features import (
    SOURCE_SHA256,
    atomic_csv,
    atomic_json,
    canonical,
    descriptor_features,
    regression_metrics,
    sha256,
)


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 22, 33, 44, 55)


def load_predictions(root: Path) -> tuple[pd.DataFrame, str]:
    table = root / "runs/tables/dgsolvdb1_zero_tune_multiseed_v1/ensemble_predictions.csv"
    if table.is_file():
        return pd.read_csv(table), sha256(table)
    members = []
    hashes = []
    for seed in SEEDS:
        path = root / f"runs/external_transfer/dgsolvdb1_zero_tune/seed{seed}_v1/predictions.csv"
        if not path.is_file():
            raise RuntimeError(f"missing dGsolvDB1 seed prediction: {seed}")
        frame = pd.read_csv(path).sort_values("source_index").reset_index(drop=True)
        members.append(frame)
        hashes.append(sha256(path))
    reference = members[0][["source_index", "solute", "solvent", "target", "eligible"]].copy()
    for frame in members[1:]:
        if not reference[["source_index", "solute", "solvent", "target", "eligible"]].equals(
            frame[["source_index", "solute", "solvent", "target", "eligible"]]
        ):
            raise RuntimeError("seed prediction rows do not align")
    for method in ("direct_base", "raw_anchor", "base_residual", "direct_delta"):
        reference[method] = np.column_stack(
            [frame[method].to_numpy(dtype=float) for frame in members]
        ).mean(axis=1)
    import hashlib

    digest = hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()
    return reference, digest


def references(value: object) -> tuple[str, ...]:
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(sorted({str(item) for item in parsed if str(item).startswith("Ref. ")}))


def cluster_bootstrap(frame: pd.DataFrame, samples: int, seed: int) -> dict[str, float]:
    clusters = sorted(frame["solute"].unique())
    by_cluster = {name: frame.index[frame["solute"] == name].to_numpy() for name in clusters}
    rng = np.random.default_rng(seed)
    values = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        chosen = rng.choice(clusters, size=len(clusters), replace=True)
        rows = np.concatenate([by_cluster[name] for name in chosen])
        subset = frame.loc[rows]
        target = subset["target"].to_numpy(dtype=float)
        learned = regression_metrics(target, subset["direct_delta"].to_numpy(dtype=float))["rmse"]
        analytic = regression_metrics(target, subset["base_residual"].to_numpy(dtype=float))["rmse"]
        values[index] = learned - analytic
    target = frame["target"].to_numpy(dtype=float)
    observed = (
        regression_metrics(target, frame["direct_delta"].to_numpy(dtype=float))["rmse"]
        - regression_metrics(target, frame["base_residual"].to_numpy(dtype=float))["rmse"]
    )
    return {
        "rmse_learned_minus_analytic": float(observed),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "probability_learned_better": float(np.mean(values < 0.0)),
        "clusters": int(len(clusters)),
        "bootstrap_samples": int(samples),
    }


def metric_row(frame: pd.DataFrame, label: str, value: str) -> dict[str, object]:
    target = frame["target"].to_numpy(dtype=float)
    learned = regression_metrics(target, frame["direct_delta"].to_numpy(dtype=float))
    analytic = regression_metrics(target, frame["base_residual"].to_numpy(dtype=float))
    return {
        "stratum": label,
        "value": value,
        "rows": int(len(frame)),
        "solutes": int(frame["solute"].nunique()),
        "learned_rmse": learned["rmse"],
        "analytic_rmse": analytic["rmse"],
        "learned_minus_analytic_rmse": learned["rmse"] - analytic["rmse"],
        "learned_mae": learned["mae"],
        "analytic_mae": analytic["mae"],
        "learned_minus_analytic_mae": learned["mae"] - analytic["mae"],
        "winner": "learned" if learned["rmse"] < analytic["rmse"] else "analytic",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="dgsolvdb1_learned_vs_analytic_v1")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-strata", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    if not 1000 <= args.bootstrap_samples <= 50000:
        raise SystemExit("invalid bootstrap size")
    source_path = root / DATA_RELATIVE
    mnsol_path = root / "data/raw/mnsol.csv"
    predictions, prediction_sha256 = load_predictions(root)
    predictions = predictions.loc[predictions["eligible"].astype(bool)].copy().reset_index(drop=True)
    clusters = pd.read_csv(root / "splits/dgsolvdb1_clusters.csv").set_index("source_index")["solute_cluster"]
    if not predictions["source_index"].isin(clusters.index).all():
        raise RuntimeError("External query identities differ from the frozen cluster registry")
    # Opaque IDs preserve the original cluster order across RDKit canonicalization versions.
    predictions["solute"] = predictions["source_index"].map(clusters)
    if predictions[["direct_delta", "base_residual", "target"]].isna().any().any():
        raise RuntimeError("eligible paired comparison contains missing values")
    if sha256(source_path) != DATA_SHA256 or sha256(mnsol_path) != SOURCE_SHA256:
        raise RuntimeError("locked input changed")
    run_dir = root / "runs/analyses" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "source_sha256": DATA_SHA256,
        "mnsol_sha256": SOURCE_SHA256,
        "prediction_sha256": prediction_sha256,
        "bootstrap_samples": args.bootstrap_samples,
        "distance_bins": "tertiles frozen from MNSol same-solute solvent-pair descriptor distance",
        "test_error_used_for_bins_or_routing": False,
        "posthoc_selector_trained": False,
        "threads": 1,
        "gpu_visible": False,
    }
    atomic_json(run_dir / "run_config.json", config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return

    source = pd.read_csv(source_path, usecols=["Source_all", "Solute SMILES", "Solvent SMILES"])
    predictions["source"] = predictions["source_index"].map(source["Source_all"])
    predictions["references"] = predictions["source"].map(references)
    predictions["solvent_canonical"] = predictions["source_index"].map(source["Solvent SMILES"]).map(canonical)
    if predictions["solvent_canonical"].isna().any():
        raise RuntimeError("invalid external solvent during distance audit")

    mnsol = pd.read_csv(mnsol_path, usecols=["SMILES1", "SMILES2"])
    mnsol["solute"] = mnsol["SMILES1"].map(canonical)
    mnsol["solvent"] = mnsol["SMILES2"].map(canonical)
    mnsol = mnsol.dropna(subset=["solute", "solvent"])
    scaler = StandardScaler().fit(descriptor_features(mnsol["solvent"].tolist()))
    mnsol_desc = scaler.transform(descriptor_features(mnsol["solvent"].tolist()))
    training_distances = []
    for _, group in mnsol.groupby("solute", sort=False):
        rows = group.index.to_numpy()
        local = mnsol.index.get_indexer(rows)
        for i in range(len(local)):
            for j in range(i + 1, len(local)):
                training_distances.append(float(np.linalg.norm(mnsol_desc[local[i]] - mnsol_desc[local[j]])))
    q1, q2 = np.quantile(np.asarray(training_distances), [1 / 3, 2 / 3])
    external_desc = scaler.transform(descriptor_features(predictions["solvent_canonical"].tolist()))
    predictions["nearest_anchor_descriptor_distance"] = np.nan
    for _, group in predictions.groupby("solute", sort=False):
        rows = group.index.to_numpy()
        if len(rows) < 2:
            continue
        values = external_desc[rows]
        distance = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        predictions.loc[rows, "nearest_anchor_descriptor_distance"] = distance.min(axis=1)
    predictions["distance_stratum"] = pd.cut(
        predictions["nearest_anchor_descriptor_distance"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["near", "mid", "far"],
        include_lowest=True,
    ).astype(str)
    predictions["absolute_error_learned"] = np.abs(predictions["direct_delta"] - predictions["target"])
    predictions["absolute_error_analytic"] = np.abs(predictions["base_residual"] - predictions["target"])
    predictions["paired_absolute_error_learned_minus_analytic"] = (
        predictions["absolute_error_learned"] - predictions["absolute_error_analytic"]
    )

    source_rows = []
    all_refs = sorted({item for values in predictions["references"] for item in values})
    for reference in all_refs:
        subset = predictions[predictions["references"].map(lambda values: reference in values)]
        row = metric_row(subset, "source_reference", reference)
        if len(subset) >= 20 and subset["solute"].nunique() >= 5:
            row.update(cluster_bootstrap(subset, args.bootstrap_samples, 20261123 + len(source_rows)))
        source_rows.append(row)
    distance_rows = [
        metric_row(subset, "descriptor_distance", str(name))
        for name, subset in predictions.groupby("distance_stratum", sort=True)
    ]
    source_table = pd.DataFrame(source_rows).sort_values(["rows", "value"], ascending=[False, True])
    distance_table = pd.DataFrame(distance_rows)
    marker = run_dir / "injected_strata_failure_seen.txt"
    if args.fault_after_strata and not marker.exists():
        atomic_csv(run_dir / "source_strata.partial.csv", source_table)
        marker.write_text("exit_code=42\n", encoding="utf-8")
        raise SystemExit(42)
    source_out = run_dir / "source_strata.csv"
    distance_out = run_dir / "distance_strata.csv"
    rows_out = run_dir / "paired_rows.csv"
    atomic_csv(source_out, source_table)
    atomic_csv(distance_out, distance_table)
    atomic_csv(rows_out, predictions)
    overall = cluster_bootstrap(predictions, args.bootstrap_samples, 20261123)
    summary = {
        **config,
        "status": "complete",
        "rows": int(len(predictions)),
        "solutes": int(predictions["solute"].nunique()),
        "distance_thresholds_from_mnsol": {"q33": float(q1), "q67": float(q2)},
        "overall_cluster_bootstrap": overall,
        "interpretation": "positive learned-minus-analytic RMSE favors analytic transport; no route selector was fit",
        "source_strata_sha256": sha256(source_out),
        "distance_strata_sha256": sha256(distance_out),
        "paired_rows_sha256": sha256(rows_out),
    }
    atomic_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = (47, 71, 97, 113, 131)
METHODS = (
    "solvgnn",
    "solvgnn_analytic",
    "solvgnn_analytic_safeguarded",
    "anchordelta",
)
LABELS = {
    "solvgnn": "SolvGNN",
    "solvgnn_analytic": "SolvGNN + analytic anchor (full)",
    "solvgnn_analytic_safeguarded": "SolvGNN + analytic anchor (validation-safeguarded)",
    "anchordelta": "AnchorDelta",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(target: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    error = prediction - target
    return float(np.sqrt(np.mean(error**2))), float(np.mean(np.abs(error)))


def cluster_bootstrap(
    frame: pd.DataFrame,
    first: str,
    second: str,
    repeats: int = 10_000,
) -> dict[str, float]:
    groups = [part.index.to_numpy() for _, part in frame.groupby(["seed", "solute"], sort=True)]
    rng = np.random.default_rng(20261123)
    differences = np.empty(repeats, dtype=np.float64)
    target = frame["target"].to_numpy(dtype=np.float64)
    first_prediction = frame[first].to_numpy(dtype=np.float64)
    second_prediction = frame[second].to_numpy(dtype=np.float64)
    for repeat in range(repeats):
        sampled = rng.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([groups[index] for index in sampled])
        first_rmse, _ = metrics(target[indices], first_prediction[indices])
        second_rmse, _ = metrics(target[indices], second_prediction[indices])
        differences[repeat] = first_rmse - second_rmse
    observed_first, _ = metrics(target, first_prediction)
    observed_second, _ = metrics(target, second_prediction)
    return {
        "first_minus_second_rmse": observed_first - observed_second,
        "ci95_low": float(np.quantile(differences, 0.025)),
        "ci95_high": float(np.quantile(differences, 0.975)),
        "bootstrap_repeats": repeats,
        "clusters": len(groups),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-template", default="seed{seed}_solvgnn_deterministic_v3")
    parser.add_argument("--output-prefix", default="solvgnn_mnsol")
    parser.add_argument("--report-name", default="solvgnn_comparison.md")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    base = root / "runs/baselines/solvgnn"
    table_dir = root / "runs/tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    provenance: list[dict[str, object]] = []
    for seed in SEEDS:
        run_name = args.run_template.format(seed=seed)
        if Path(run_name).name != run_name or "{seed}" in run_name:
            raise SystemExit("invalid run template")
        run_dir = base / run_name
        metric_path = run_dir / "metrics_v2.json"
        original_metric_path = run_dir / "metrics.json"
        prediction_path = run_dir / "predictions_v2.csv"
        sealed_path = run_dir / "sealed_predictions_v2.csv"
        if (
            not metric_path.exists()
            or not original_metric_path.exists()
            or not prediction_path.exists()
            or not sealed_path.exists()
        ):
            raise SystemExit(f"incomplete formal run for seed {seed}")
        payload = json.loads(metric_path.read_text(encoding="utf-8"))
        original = json.loads(original_metric_path.read_text(encoding="utf-8"))
        if (
            payload.get("status") != "complete"
            or original.get("status") != "complete"
            or not original.get("performance_eligible")
        ):
            raise SystemExit(f"ineligible run for seed {seed}")
        if payload["source_prediction_sha256"] != original["prediction_sha256"]:
            raise SystemExit(f"v2 source prediction hash mismatch for seed {seed}")
        if payload["prediction_sha256"] != sha256(prediction_path):
            raise SystemExit(f"prediction hash mismatch for seed {seed}")
        if payload["sealed_prediction_sha256"] != sha256(sealed_path):
            raise SystemExit(f"sealed prediction hash mismatch for seed {seed}")
        prediction = pd.read_csv(prediction_path)
        prediction["seed"] = seed
        predictions.append(prediction)
        provenance.append(
            {
                "seed": seed,
                "prediction_sha256": payload["prediction_sha256"],
                "sealed_prediction_sha256": payload["sealed_prediction_sha256"],
                "source_prediction_sha256": payload["source_prediction_sha256"],
                "anchor_prediction_sha256": original["anchor_prediction_sha256"],
                "best_epoch_zero_based": original["best_epoch_zero_based"],
                "final_refit_epochs": original["final_refit_epochs"],
                "coverage": payload["coverage"],
                "test_rows": original["split_rows"]["test"],
            }
        )
        for scope, mask in (
            ("full_test", np.ones(len(prediction), dtype=bool)),
            ("anchor_eligible", prediction["comparison_eligible"].astype(bool).to_numpy()),
        ):
            target = prediction.loc[mask, "target"].to_numpy(dtype=np.float64)
            for method in METHODS:
                rmse, mae = metrics(
                    target, prediction.loc[mask, method].to_numpy(dtype=np.float64)
                )
                rows.append(
                    {
                        "seed": seed,
                        "scope": scope,
                        "method": method,
                        "n": int(mask.sum()),
                        "rmse": rmse,
                        "mae": mae,
                    }
                )
    per_seed = pd.DataFrame(rows)
    summary = (
        per_seed.groupby(["scope", "method"], sort=False)
        .agg(
            seeds=("seed", "nunique"),
            n_mean=("n", "mean"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
        )
        .reset_index()
    )
    combined = pd.concat(predictions, ignore_index=True)
    eligible = combined[combined["comparison_eligible"].astype(bool)].reset_index(drop=True)
    bootstrap = {
        "solvgnn_analytic_vs_anchordelta": cluster_bootstrap(
            eligible, "solvgnn_analytic", "anchordelta"
        ),
        "solvgnn_analytic_safeguarded_vs_anchordelta": cluster_bootstrap(
            eligible, "solvgnn_analytic_safeguarded", "anchordelta"
        ),
        "solvgnn_vs_anchordelta": cluster_bootstrap(
            eligible, "solvgnn", "anchordelta"
        ),
    }
    per_seed.to_csv(table_dir / f"{args.output_prefix}_per_seed.csv", index=False)
    summary.to_csv(table_dir / f"{args.output_prefix}_mean_std.csv", index=False)
    combined.to_csv(table_dir / f"{args.output_prefix}_all_predictions.csv", index=False)
    (table_dir / f"{args.output_prefix}_provenance.json").write_text(
        json.dumps({"runs": provenance, "cluster_bootstrap": bootstrap}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# SolvGNN matched-protocol MNSol report",
        "",
        "All values below are self-rerun on the frozen solvent-group splits. "
        "No official pretrained SolvGNN checkpoint was used because its training corpus includes MNSol.",
        "",
        "## Five-split aggregate",
        "",
        "| Scope | Method | RMSE (mean +/- std) | MAE (mean +/- std) | Seeds |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {LABELS[row.method]} | {row.rmse_mean:.4f} +/- {row.rmse_std:.4f} "
            f"| {row.mae_mean:.4f} +/- {row.mae_std:.4f} | {int(row.seeds)} |"
        )
    lines += [
        "",
        "## Per-seed anchor-eligible comparison",
        "",
        "| Seed | N | SolvGNN RMSE | Full analytic RMSE | Safeguarded analytic RMSE | AnchorDelta RMSE |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    eligible_rows = per_seed[per_seed["scope"] == "anchor_eligible"]
    pivot = eligible_rows.pivot(index=["seed", "n"], columns="method", values="rmse").reset_index()
    for row in pivot.itertuples(index=False):
        lines.append(
            f"| {row.seed} | {row.n} | {row.solvgnn:.4f} | {row.solvgnn_analytic:.4f} "
            f"| {row.solvgnn_analytic_safeguarded:.4f} | {row.anchordelta:.4f} |"
        )
    lines += ["", "## Cluster bootstrap", ""]
    for name, result in bootstrap.items():
        lines.append(
            f"- {name}: first-minus-second RMSE = {result['first_minus_second_rmse']:.4f}, "
            f"95% CI [{result['ci95_low']:.4f}, {result['ci95_high']:.4f}], "
            f"{result['clusters']} seed-solute clusters, {result['bootstrap_repeats']} resamples."
        )
    lines += [
        "",
        "## Protocol audit",
        "",
        "- Official source commit is locked and left unmodified.",
        "- Test labels are zero-masked during graph construction and all training stages.",
        "- Validation alone selects the epoch and analytic-anchor rule; the final model is refit on train + validation.",
        "- Target-blind SolvGNN outputs are sealed and hashed before AnchorDelta predictions are joined.",
        "- The official pretrained checkpoint is excluded from scoring because its published training corpus contains MNSol.",
        "- The five seeds define pre-confirmed solvent-group splits, not independent datasets; rows can recur across splits.",
        "- Seed-solute bootstrap intervals are descriptive paired robustness evidence and do not remove dependence from cross-split row reuse.",
    ]
    if Path(args.report_name).name != args.report_name:
        raise SystemExit("invalid report name")
    (table_dir / args.report_name).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

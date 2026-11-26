from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_features import SOURCE_SHA256, atomic_csv, atomic_json, sha256


SEEDS = (47, 71, 97, 113, 131)


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-tag", default="mnsol_chemprop_dmpnn_multiseed_v1")
    parser.add_argument("--run-prefix", default="mnsol_chemprop_dmpnn_seed")
    parser.add_argument("--baseline-label", default="Chemprop 2.2.1 two-component D-MPNN trained from scratch")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        run_dir = root / f"runs/neural_baselines/{args.run_prefix}{seed}_v1"
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        prediction_path = run_dir / "predictions.csv"
        if metrics.get("status") != "complete" or metrics.get("source_sha256") != SOURCE_SHA256:
            raise RuntimeError(f"incomplete or source-mismatched seed {seed}")
        if metrics.get("prediction_sha256") != sha256(prediction_path):
            raise RuntimeError(f"prediction hash mismatch for seed {seed}")
        rows.append({
            "seed": seed,
            "eligible_test_rows": int(metrics["eligible_test_rows"]),
            "coverage": float(metrics["coverage"]),
            "chemprop_rmse": float(metrics["chemprop_metrics_same_rows"]["rmse"]),
            "anchor_rmse": float(metrics["anchor_metrics_same_rows"]["rmse"]),
            "relative_anchor_rmse_improvement": float(metrics["relative_anchor_rmse_improvement"]),
            "large_gain_gate_passed": bool(metrics["anchor_large_gain_gate_passed"]),
            "prediction_sha256": metrics["prediction_sha256"],
        })
    table = pd.DataFrame(rows)
    chemprop_mean, chemprop_std = mean_std(table["chemprop_rmse"].tolist())
    anchor_mean, anchor_std = mean_std(table["anchor_rmse"].tolist())
    gain_mean, gain_std = mean_std(table["relative_anchor_rmse_improvement"].tolist())
    coverage_mean, coverage_std = mean_std(table["coverage"].tolist())
    summary = {
        "status": "complete",
        "dataset": "MNSol",
        "protocol": "same unseen-solvent 8:1:1 split and same eligible test rows per seed",
        "seeds": list(SEEDS),
        "source_sha256": SOURCE_SHA256,
        "baseline": args.baseline_label,
        "chemprop_rmse_mean": chemprop_mean,
        "chemprop_rmse_sample_std": chemprop_std,
        "anchor_rmse_mean": anchor_mean,
        "anchor_rmse_sample_std": anchor_std,
        "relative_anchor_rmse_improvement_mean": gain_mean,
        "relative_anchor_rmse_improvement_sample_std": gain_std,
        "coverage_mean": coverage_mean,
        "coverage_sample_std": coverage_std,
        "large_gain_gate_pass_count": int(table["large_gain_gate_passed"].sum()),
        "large_gain_gate_definition": "anchor RMSE at least 10% below D-MPNN on the same rows",
        "claim_limit": "This is a same-protocol modern neural baseline, not evidence of superiority to every published SOTA.",
    }
    output = root / "runs/tables" / args.output_tag
    atomic_csv(output / "per_seed.csv", table)
    atomic_json(output / "summary.json", summary)
    lines = [
        "# MNSol unseen-solvent: anchor vs two-component D-MPNN",
        "",
        "| Seed | Eligible | Coverage | D-MPNN RMSE | Anchor RMSE | Relative reduction | Gate |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['eligible_test_rows']} | {row['coverage']:.2%} | "
            f"{row['chemprop_rmse']:.6f} | {row['anchor_rmse']:.6f} | "
            f"{row['relative_anchor_rmse_improvement']:.2%} | {'pass' if row['large_gain_gate_passed'] else 'fail'} |"
        )
    lines.extend([
        "",
        f"D-MPNN RMSE: {chemprop_mean:.6f} +/- {chemprop_std:.6f}; anchor RMSE: {anchor_mean:.6f} +/- {anchor_std:.6f}.",
        f"Mean paired relative reduction: {gain_mean:.2%} +/- {gain_std:.2%}; gate passes: {summary['large_gain_gate_pass_count']}/5.",
        "",
        f"Baseline: {args.baseline_label}. This table is same-protocol evidence only and is not a blanket published-SOTA claim.",
    ])
    (output / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

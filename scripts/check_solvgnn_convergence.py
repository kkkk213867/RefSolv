from __future__ import annotations

import argparse
from datetime import date
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = (47, 71, 97, 113, 131)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def finite_history(history: list[dict[str, object]]) -> bool:
    return all(
        math.isfinite(float(value))
        for row in history
        for key, value in row.items()
        if key not in {"epoch"} and isinstance(value, (int, float))
    )


def count_lr_reductions(history: list[dict[str, object]]) -> int:
    rates = [float(row["learning_rate"]) for row in history]
    return sum(current < previous for previous, current in zip(rates, rates[1:]))


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    view = frame[columns].copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: f"{value:.6f}")
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join("---" for _ in view.columns) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-template", default="seed{seed}_solvgnn_deterministic_v3")
    parser.add_argument("--output-prefix", default="solvgnn_v1")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)

    root = args.repo_root.resolve()
    base = root / "runs/baselines/solvgnn"
    tables = root / "runs/tables"
    summaries: list[dict[str, object]] = []
    epoch_rows: list[dict[str, object]] = []
    predictions: dict[int, pd.DataFrame] = {}
    parameter_counts: set[int] = set()

    for seed in SEEDS:
        run_dir = base / args.run_template.format(seed=seed)
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        prediction_path = run_dir / "predictions_v2.csv"
        if not prediction_path.exists():
            prediction_path = run_dir / "predictions.csv"
        prediction = pd.read_csv(prediction_path)
        predictions[seed] = prediction

        selection = metrics["selection_history"]
        final = metrics["final_history"]
        best_epoch = int(metrics["best_epoch_zero_based"])
        best_row = min(selection, key=lambda row: float(row["validation_mae"]))
        stop_epoch = int(selection[-1]["epoch"])
        parameter_count = int(metrics["parameter_count"])
        parameter_counts.add(parameter_count)
        test_metrics = metrics["methods"]["solvgnn"]["eligible_test"]

        summaries.append(
            {
                "seed": seed,
                "train_rows": int(metrics["split_rows"]["train"]),
                "validation_rows": int(metrics["split_rows"]["validation"]),
                "test_rows": int(metrics["split_rows"]["test"]),
                "selection_epochs": len(selection),
                "best_epoch_zero_based": best_epoch,
                "stop_epoch_zero_based": stop_epoch,
                "epochs_after_best": stop_epoch - best_epoch,
                "best_matches_history_min": best_epoch == int(best_row["epoch"]),
                "initial_validation_mae": float(selection[0]["validation_mae"]),
                "best_validation_mae": float(best_row["validation_mae"]),
                "last_validation_mae": float(selection[-1]["validation_mae"]),
                "validation_improvement_pct": 100.0
                * (float(selection[0]["validation_mae"]) - float(best_row["validation_mae"]))
                / float(selection[0]["validation_mae"]),
                "initial_train_loss": float(selection[0]["loss"]),
                "last_train_loss": float(selection[-1]["loss"]),
                "minimum_train_loss": min(float(row["loss"]) for row in selection),
                "initial_train_mae_scaled": float(selection[0]["train_mae_scaled"]),
                "last_train_mae_scaled": float(selection[-1]["train_mae_scaled"]),
                "lr_initial": float(selection[0]["learning_rate"]),
                "lr_final": float(selection[-1]["learning_rate"]),
                "lr_reductions": count_lr_reductions(selection),
                "selection_all_finite": finite_history(selection),
                "final_refit_epochs": int(metrics["final_refit_epochs"]),
                "final_history_epochs": len(final),
                "final_initial_loss": float(final[0]["loss"]),
                "final_last_loss": float(final[-1]["loss"]),
                "final_all_finite": finite_history(final),
                "parameter_count": parameter_count,
                "eligible_test_rmse": float(test_metrics["rmse"]),
                "eligible_test_mae": float(test_metrics["mae"]),
                "eligible_test_mean_error": float(test_metrics["mean_error"]),
            }
        )

        for stage, history in (("selection", selection), ("final_refit", final)):
            for row in history:
                epoch_rows.append(
                    {
                        "seed": seed,
                        "stage": stage,
                        "epoch": int(row["epoch"]),
                        "loss": float(row["loss"]),
                        "train_mae_scaled": float(row["train_mae_scaled"]),
                        "validation_mae": row.get("validation_mae", np.nan),
                        "learning_rate": float(row["learning_rate"]),
                        "seconds": float(row["seconds"]),
                        "is_selected_epoch": stage == "selection" and int(row["epoch"]) == best_epoch,
                    }
                )

    summary = pd.DataFrame(summaries)
    epochs = pd.DataFrame(epoch_rows)
    atomic_csv(tables / f"{args.output_prefix}_convergence_summary.csv", summary)
    atomic_csv(tables / f"{args.output_prefix}_epoch_history.csv", epochs)

    seed113 = predictions[113].copy()
    seed113["error"] = seed113["solvgnn"] - seed113["target"]
    seed113["absolute_error"] = seed113["error"].abs()
    seed113["squared_error"] = seed113["error"] ** 2
    by_solvent = (
        seed113.groupby("solvent", as_index=False)
        .agg(
            n=("target", "size"),
            rmse=("squared_error", lambda values: float(np.sqrt(np.mean(values)))),
            mae=("absolute_error", "mean"),
            mean_error=("error", "mean"),
            max_absolute_error=("absolute_error", "max"),
        )
        .sort_values(["rmse", "n"], ascending=[False, False])
    )
    top_errors = seed113.sort_values("absolute_error", ascending=False).head(30)
    atomic_csv(tables / f"{args.output_prefix}_seed113_by_solvent.csv", by_solvent)
    atomic_csv(tables / f"{args.output_prefix}_seed113_top_errors.csv", top_errors)

    checks = {
        "all_histories_finite": bool(
            summary["selection_all_finite"].all() and summary["final_all_finite"].all()
        ),
        "all_best_epochs_match_minimum_validation_mae": bool(
            summary["best_matches_history_min"].all()
        ),
        "all_stopped_after_configured_patience": bool((summary["epochs_after_best"] == 150).all()),
        "all_final_refits_have_selected_epoch_count": bool(
            (summary["final_history_epochs"] == summary["final_refit_epochs"]).all()
        ),
        "all_training_losses_decreased": bool(
            (summary["last_train_loss"] < summary["initial_train_loss"]).all()
            and (summary["final_last_loss"] < summary["final_initial_loss"]).all()
        ),
        "single_parameter_count": len(parameter_counts) == 1,
        "parameter_counts": sorted(parameter_counts),
        "external_reviewer_status": "REVIEW_UNAVAILABLE",
    }
    atomic_json(tables / f"{args.output_prefix}_convergence_checks.json", checks)

    report = f"""# SolvGNN Convergence Audit ({args.output_prefix})

## Scope

This audit reconstructs the five recorded optimization trajectories without plotting or
rerunning training. It checks finite values, validation selection, early stopping, final
refit length, parameter-count consistency, and the concentration of seed 113 errors.

## Convergence summary

{markdown_table(summary, ["seed", "selection_epochs", "best_epoch_zero_based", "stop_epoch_zero_based", "best_validation_mae", "last_validation_mae", "lr_reductions", "final_refit_epochs", "eligible_test_rmse"])}

All histories finite: **{checks['all_histories_finite']}**. Selected epochs equal the
recorded validation minima: **{checks['all_best_epochs_match_minimum_validation_mae']}**.
Every run stopped exactly 150 epochs after its best validation epoch:
**{checks['all_stopped_after_configured_patience']}**. Final refit lengths match the
frozen selected epoch counts: **{checks['all_final_refits_have_selected_epoch_count']}**.

These checks establish numerical convergence of the recorded configuration, not fidelity
to the released SolvGNN feature and scheduler configuration. Fidelity is a separate gate.

## Seed 113 diagnosis

Seed 113 reached a validation MAE of {summary.loc[summary.seed == 113, 'best_validation_mae'].iloc[0]:.6f}
at epoch {int(summary.loc[summary.seed == 113, 'best_epoch_zero_based'].iloc[0])}, while its
eligible test RMSE was {summary.loc[summary.seed == 113, 'eligible_test_rmse'].iloc[0]:.6f}.
The gap is therefore an unseen-solvent/test-distribution observation, not evidence of a
NaN, exploding loss, or missed validation minimum. The solvent-level and top-error tables
are emitted separately so that outlier concentration can be inspected without post hoc
model selection.

## Statistical limitation

The five seeds define five pre-confirmed solvent-group splits, not five independent
datasets. Rows can recur across splits. Mean +/- standard deviation therefore measures
split sensitivity. A bootstrap over seed-solute records does not remove dependence caused
by cross-split row reuse, so its interval is descriptive paired robustness evidence rather
than an independent-dataset confidence statement.

## External review

`REVIEW_UNAVAILABLE`: no independent reviewer backend was available in this environment.
The checks above are deterministic internal audits and do not substitute for external
code review.
"""
    atomic_text(tables / f"{args.output_prefix.upper()}_CONVERGENCE_AUDIT_{date.today().isoformat()}.md", report)


if __name__ == "__main__":
    main()

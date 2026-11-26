from __future__ import annotations

from runtime_paths import read_sdf

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PREDICTION_SHA256 = "b374de78371179ecad0e276b20b490dd11fad7e258e6ca8d5b237e871927aa22"
EXPECTED_SDF_SHA256 = "4ed8236e81a11030ebc09a8be0110b594afe8e235d8d27a9a05040982ccfe198"
R_KCAL = 1.98720425864083e-3
TEMPERATURE_K = 298.15
LOGK_TO_DG = -R_KCAL * TEMPERATURE_K * 2.302585092994046
TARGET_PROPERTIES = {
    "hexadecane": "logK (HEXADECANE)",
    "carbon_tetrachloride": "logK (CARBON TETRACHLORIDE)",
    "chloroform": "logK (CHLOROFORM)",
}
SEEDS = (11, 22, 33, 44, 55)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def canonical_molecule(molecule: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)


def rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(target - prediction))))


def mae(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(target - prediction)))


def paired_bootstrap(
    target: np.ndarray,
    baseline: np.ndarray,
    prediction: np.ndarray,
    samples: int = 10000,
    seed: int = 20261102,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    count = len(target)
    improvements = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        chosen = rng.integers(0, count, size=count)
        improvements[index] = rmse(target[chosen], baseline[chosen]) - rmse(
            target[chosen], prediction[chosen]
        )
    return {
        "absolute_rmse_improvement": rmse(target, baseline) - rmse(target, prediction),
        "bootstrap_ci95_low": float(np.quantile(improvements, 0.025)),
        "bootstrap_ci95_high": float(np.quantile(improvements, 0.975)),
        "bootstrap_probability_improvement_gt_0": float(np.mean(improvements > 0.0)),
        "bootstrap_samples": samples,
    }


def evaluate_mask(frame: pd.DataFrame, mask: np.ndarray) -> dict[str, object]:
    target = frame.loc[mask, "target_dg_kcal_mol"].to_numpy(dtype=np.float64)
    baseline = frame.loc[mask, "base_ensemble"].to_numpy(dtype=np.float64)
    prediction = frame.loc[mask, "ensemble_prediction"].to_numpy(dtype=np.float64)
    seed_rmse = [
        rmse(target, frame.loc[mask, f"seed_{seed}"].to_numpy(dtype=np.float64))
        for seed in SEEDS
    ]
    seed_mae = [
        mae(target, frame.loc[mask, f"seed_{seed}"].to_numpy(dtype=np.float64))
        for seed in SEEDS
    ]
    baseline_rmse = rmse(target, baseline)
    prediction_rmse = rmse(target, prediction)
    return {
        "count": int(mask.sum()),
        "base_rmse": baseline_rmse,
        "base_mae": mae(target, baseline),
        "seed_rmse_mean": float(np.mean(seed_rmse)),
        "seed_rmse_std": float(np.std(seed_rmse, ddof=1)),
        "seed_mae_mean": float(np.mean(seed_mae)),
        "seed_mae_std": float(np.std(seed_mae, ddof=1)),
        "ensemble_rmse": prediction_rmse,
        "ensemble_mae": mae(target, prediction),
        "relative_rmse_gain_vs_frozen_base": 1.0 - prediction_rmse / baseline_rmse,
        "paired_bootstrap": paired_bootstrap(target, baseline, prediction),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="solvatum_multitarget_frozen_v1")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-alignment", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    run_dir = root / "runs/external_holdout" / args.run_tag
    prediction_path = run_dir / "frozen_external_predictions.csv"
    config_path = run_dir / "frozen_config.json"
    sdf_path = root / "data/raw/solvatum.sdf"
    from frozen_reference import verify_frozen
    if not verify_frozen(root, prediction_path, "external_holdout/solvatum_multitarget_frozen_v1/frozen_external_predictions.csv.gz", EXPECTED_PREDICTION_SHA256):
        raise RuntimeError("frozen prediction hash changed")
    if sha256(sdf_path) != EXPECTED_SDF_SHA256:
        raise RuntimeError("Solv@TUM source hash changed")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_selected = {
        "hexadecane": "pair_mean_blend_1.00",
        "carbon_tetrachloride": "pair_median_blend_1.00",
        "chloroform": "pair_mean_blend_1.00",
    }
    if (
        config.get("status") != "frozen_complete"
        or config.get("prediction_sha256") != sha256(prediction_path)
        or config.get("external_target_logk_values_read") is not False
        or {
            name: details["selected_candidate"]
            for name, details in config["target_results"].items()
        }
        != expected_selected
    ):
        raise RuntimeError("frozen configuration is not eligible for blind evaluation")
    predictions = pd.read_csv(prediction_path)
    preflight = {
        "status": "audit_only" if args.audit_only else "unlocking_once",
        "prediction_sha256": sha256(prediction_path),
        "external_rows": len(predictions),
        "target_counts": predictions.groupby("target").size().to_dict(),
        "assisted_counts": predictions.loc[
            predictions["anchor_measurements"] > 0
        ].groupby("target").size().to_dict(),
        "multi_anchor_counts": predictions.loc[
            predictions["distinct_anchor_solvents"] >= 3
        ].groupby("target").size().to_dict(),
        "target_logk_values_read": False,
        "evaluation_protocol": "one-time blind evaluation after prediction hash freeze",
    }
    atomic_json(run_dir / "evaluation_preflight.json", preflight)
    if args.audit_only:
        print(json.dumps(preflight, indent=2))
        return

    label_rows = []
    supplier = read_sdf(sdf_path)
    for molecule in supplier:
        if molecule is None:
            continue
        solute = canonical_molecule(molecule)
        for target, property_name in TARGET_PROPERTIES.items():
            if molecule.HasProp(property_name):
                label_rows.append(
                    {
                        "target": target,
                        "solute": solute,
                        "target_logk": float(molecule.GetProp(property_name)),
                        "target_dg_kcal_mol": LOGK_TO_DG * float(molecule.GetProp(property_name)),
                    }
                )
    labels = pd.DataFrame(label_rows)
    if labels.duplicated(["target", "solute"]).any():
        raise RuntimeError("Solv@TUM target labels are not unique")
    aligned = predictions.merge(
        labels,
        on=["target", "solute"],
        how="left",
        validate="many_to_one",
    )
    if aligned[["target_logk", "target_dg_kcal_mol"]].isna().any().any():
        raise RuntimeError("blind target labels failed to align")
    aligned_path = run_dir / "unlocked_aligned_rows.csv"
    atomic_csv(aligned_path, aligned)
    unlock_state = {
        "status": "labels_aligned",
        "aligned_rows_sha256": sha256(aligned_path),
        "target_logk_values_read": True,
        "prediction_sha256": sha256(prediction_path),
    }
    atomic_json(run_dir / "unlock_state.json", unlock_state)
    marker = run_dir / "injected_alignment_failure_seen.txt"
    if args.fault_after_alignment and not marker.exists():
        marker.write_text(unlock_state["aligned_rows_sha256"] + "\n", encoding="utf-8")
        raise SystemExit(42)

    results: dict[str, object] = {}
    for target in list(TARGET_PROPERTIES) + ["pooled"]:
        target_mask = (
            np.ones(len(aligned), dtype=bool)
            if target == "pooled"
            else aligned["target"].to_numpy() == target
        )
        assisted = aligned["anchor_measurements"].to_numpy(dtype=int) > 0
        multi = aligned["distinct_anchor_solvents"].to_numpy(dtype=int) >= 3
        scenarios = {
            "all": target_mask,
            "assisted_any_anchor": target_mask & assisted,
            "assisted_at_least_3_anchor_solvents": target_mask & multi,
            "cold_no_anchor": target_mask & ~assisted,
        }
        results[target] = {
            name: evaluate_mask(aligned, mask)
            for name, mask in scenarios.items()
            if mask.sum() >= 10
        }
    final = {
        "status": "complete",
        "protocol": "one-time blind Solv@TUM evaluation with exact target-pair overlap removed",
        "prediction_sha256": sha256(prediction_path),
        "aligned_rows_sha256": sha256(aligned_path),
        "selected_candidates": expected_selected,
        "seeds": list(SEEDS),
        "targets": results,
        "target_logk_values_read": True,
        "no_post_unlock_model_selection": True,
    }
    atomic_json(run_dir / "external_metrics.json", final)
    atomic_json(run_dir / "unlock_state.json", final)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()

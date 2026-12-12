"""Reproduce one principal MNSol analytical comparator with nested OOF references.

Run through safe_run.py for CPU affinity and a finite timeout. Completed reference
folds and validation choices are checked and reused after interruption.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, KFold

from anchor_baselines import load_frame
from core_features import aggregate, atomic_csv, atomic_json, descriptor_features, group_random_split, pair_arrays, regression_metrics, sha256
from runtime_paths import validate_identifiers
from structure_baselines import choose_candidate, combine, model_factories

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "65a4d677fd58efbec00457772dcc9c1e3ec011daf42eae87f1ca219fbdc11467"
SEEDS = (47, 71, 97, 113, 131)
MEMBERS = {"ensemble_catboost_extra_trees": ("catboost", "extra_trees"),
           "ensemble_all_trees": ("random_forest", "extra_trees", "hist_gradient", "catboost")}


def fit_predict(family: str, seed: int, threads: int, x: np.ndarray, y: np.ndarray,
                train: np.ndarray, held: np.ndarray) -> np.ndarray:
    factories = model_factories(seed * 1000, threads, 300)
    predictions = {}
    for name in MEMBERS.get(family, (family,)):
        model = factories[name]()
        model.fit(x[train], y[train])
        predictions[name] = np.asarray(model.predict(x[held]), dtype=float)
    return combine(family, predictions)


def nested_oof(frame: pd.DataFrame, x: np.ndarray, y: np.ndarray,
               population: np.ndarray, seed: int, stage: str, threads: int,
               run: Path, fault_after_first_fold: bool) -> tuple[np.ndarray, list[dict]]:
    output = np.full(len(frame), np.nan)
    choices = []
    folds = KFold(n_splits=5, shuffle=True, random_state=seed + 20261209).split(population)
    for fold, (available_i, held_i) in enumerate(folds):
        available, held = population[available_i], population[held_i]
        data_path = run / f"{stage}_fold{fold}.csv"
        record_path = run / f"{stage}_fold{fold}.json"
        if data_path.is_file() and record_path.is_file():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record.get("prediction_sha256") != sha256(data_path):
                raise RuntimeError(f"{stage}/{fold}: checkpoint checksum mismatch")
            stored = pd.read_csv(data_path)
            if not np.array_equal(stored.row_index.to_numpy(dtype=int), held):
                raise RuntimeError(f"{stage}/{fold}: held-reference rows changed")
            prediction = stored.prediction.to_numpy(dtype=float)
        else:
            groups = frame.loc[available, "solvent"].to_numpy()
            inner = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                      random_state=seed * 101 + fold + (0 if stage == "train" else 10000))
            inner_train_i, inner_val_i = next(inner.split(available, groups=groups))
            inner_train, inner_val = available[inner_train_i], available[inner_val_i]
            factories = model_factories(seed * 1000, threads, 300)
            candidate = {}
            for name, factory in factories.items():
                model = factory()
                model.fit(x[inner_train], y[inner_train])
                candidate[name] = np.asarray(model.predict(x[inner_val]), dtype=float)
            selected, scores = choose_candidate(y[inner_val], candidate)
            prediction = fit_predict(selected, seed, threads, x, y, available, held)
            record = {"fold": fold, "selected": selected, "n_available": len(available),
                      "n_inner_train": len(inner_train), "n_inner_validation": len(inner_val),
                      "n_held_reference": len(held), "inner_scores": scores}
            atomic_csv(data_path, pd.DataFrame({"row_index": held, "prediction": prediction}))
            record["prediction_sha256"] = sha256(data_path)
            atomic_json(record_path, record)
        output[held] = prediction
        choices.append(record)
        if fault_after_first_fold and stage == "train" and fold == 0:
            raise SystemExit(42)
    if not np.isfinite(output[population]).all():
        raise RuntimeError(f"{stage}: incomplete reference prediction coverage")
    return output, choices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--run-tag")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-first-fold", action="store_true")
    parser.add_argument("--fault-after-validation", action="store_true")
    args = parser.parse_args()
    args.run_tag = args.run_tag or f"seed{args.seed}"
    validate_identifiers(args)
    if args.repo_root.resolve() != ROOT or not 1 <= args.threads <= 16:
        raise SystemExit("unexpected repository root or CPU request")
    source = ROOT / "data/raw/mnsol.csv"
    if not source.is_file() or sha256(source) != SOURCE_SHA256:
        raise SystemExit("registered MNSol source is missing or changed")
    run = ROOT / "runs/oof_analytical/mnsol_tree" / args.run_tag
    config = {"seed": args.seed, "threads": args.threads, "source_sha256": SOURCE_SHA256,
              "reference_folds": 5, "inner_selection": "solvent-group 20 percent",
              "device": "cpu", "target_predictions": "frozen matched-information archive"}
    if args.audit_only:
        print(json.dumps({**config, "output": str(run.relative_to(ROOT)),
                          "gpu_visible": False}, indent=2))
        return
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) > args.threads:
        raise SystemExit("run through safe_run.py to bound CPU affinity")
    run.mkdir(parents=True, exist_ok=True)
    config_path = run / "config.json"
    if config_path.is_file():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise RuntimeError("checkpoint configuration changed")
    else:
        atomic_json(config_path, config)
    final_path = run / "metrics.json"
    predictions_path = run / "predictions.csv"
    if final_path.is_file() and predictions_path.is_file():
        saved = json.loads(final_path.read_text(encoding="utf-8"))
        if saved.get("prediction_sha256") != sha256(predictions_path):
            raise RuntimeError("completed prediction checksum mismatch")
        print(json.dumps(saved, indent=2))
        return

    frame, x, _ = load_frame(source)
    y = frame.target.to_numpy(dtype=float)
    desc = descriptor_features(frame.solvent.tolist())
    indices = np.arange(len(frame))
    split = group_random_split(frame.solvent.tolist(), args.seed)
    train, val = indices[split == "train"], indices[split == "val"]
    fit, test = indices[split != "test"], indices[split == "test"]
    decisions = json.loads((ROOT / f"results/records/same_information_controls/mnsol/mnsol_seed{args.seed}_sameinfo_v1/validation_decisions.json").read_text())
    family = decisions["selected_strong_base"]
    val_base = fit_predict(family, args.seed, args.threads, x, y, train, val)
    train_oof, train_choices = nested_oof(frame, x, y, train, args.seed, "train",
                                           args.threads, run, args.fault_after_first_fold)
    _, q_val, r_val, _ = pair_arrays(frame, val, train, desc)
    pairs = val_base[np.searchsorted(val, q_val)] + y[r_val] - train_oof[r_val]
    candidates = []
    for agg in ("mean", "median"):
        raw = aggregate(q_val, pairs, len(frame), agg)[val]
        eligible = np.isfinite(raw)
        for blend in (0.0, 0.25, 0.5, 0.75, 1.0):
            prediction = (1 - blend) * val_base[eligible] + blend * raw[eligible]
            candidates.append({"aggregation": agg, "blend": blend,
                               "validation_rmse": regression_metrics(y[val][eligible], prediction)["rmse"],
                               "eligible_rows": int(eligible.sum())})
    selected = min(candidates, key=lambda item: item["validation_rmse"])
    selection_path = run / "validation_decision.json"
    if selection_path.is_file():
        if json.loads(selection_path.read_text(encoding="utf-8")) != selected:
            raise RuntimeError("frozen validation decision changed")
    else:
        atomic_json(selection_path, selected)
    if args.fault_after_validation:
        raise SystemExit(42)

    fit_oof, fit_choices = nested_oof(frame, x, y, fit, args.seed, "fit",
                                       args.threads, run, False)
    original = pd.read_csv(ROOT / f"results/predictions/same_information_controls/mnsol/mnsol_seed{args.seed}_sameinfo_v1/predictions.csv.gz")
    if not np.array_equal(original.row_index.to_numpy(dtype=int), test):
        raise RuntimeError("outer test rows changed")
    target_base = original.strong_base.to_numpy(dtype=float)
    _, q_test, r_test, _ = pair_arrays(frame, test, fit, desc)
    pair = target_base[np.searchsorted(test, q_test)] + y[r_test] - fit_oof[r_test]
    raw = aggregate(q_test, pair, len(frame), selected["aggregation"])[test]
    eligible = np.isfinite(raw)
    if not np.array_equal(eligible, original.analytic_transport_eligible.to_numpy(dtype=bool)):
        raise RuntimeError("reference eligibility changed")
    final = target_base.copy()
    blend = selected["blend"]
    final[eligible] = (1 - blend) * target_base[eligible] + blend * raw[eligible]
    atomic_csv(predictions_path, pd.DataFrame({"row_index": test, "solute": frame.loc[test, "solute"].to_numpy(),
                                               "target": y[test], "eligible": eligible, "base": target_base,
                                               "anchordelta": original.anchordelta.to_numpy(dtype=float),
                                               "analytical_oof": final}))
    result = {**config, "status": "complete", "n_assisted": int(eligible.sum()),
              "selected_aggregation_blend": selected, "outer_target_model_family": family,
              "train_fold_model_choices": train_choices, "fit_fold_model_choices": fit_choices,
              "metrics": {"anchordelta": regression_metrics(y[test][eligible], original.anchordelta.to_numpy(dtype=float)[eligible]),
                          "analytical_oof": regression_metrics(y[test][eligible], final[eligible])},
              "prediction_sha256": sha256(predictions_path)}
    atomic_json(final_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

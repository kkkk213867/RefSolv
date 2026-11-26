from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dgsolvdb1_data import (
    DATA_RELATIVE,
    DATA_SHA256,
    EXCLUDED_SOURCE_PATTERN,
    STRUCTURE_COLUMNS,
)
from prepare_solvatum_features import (
    EXPECTED_ANCHORS_SHA256,
    EXPECTED_STRUCTURES_SHA256,
    TARGET_SOLVENTS,
)
from anchor_baselines import load_frame
from run_dgsolvdb1 import independent_structure
from core_features import (
    SOURCE_SHA256,
    atomic_csv,
    atomic_json,
    canonical,
    group_random_split,
    sha256,
)


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (47, 71, 97, 113, 131)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", default="anchor_availability_ood_audit_v1")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-before-write", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    mnsol_path = root / "data/raw/mnsol.csv"
    structures_path = root / "data/processed/solvatum/blind_target_structures.csv"
    anchors_path = root / "data/processed/solvatum/blind_non_target_anchors.csv"
    dg_path = root / DATA_RELATIVE
    expected = {
        "mnsol": (mnsol_path, SOURCE_SHA256),
        "solvatum_structures": (structures_path, EXPECTED_STRUCTURES_SHA256),
        "solvatum_anchors": (anchors_path, EXPECTED_ANCHORS_SHA256),
        "dgsolvdb1": (dg_path, DATA_SHA256),
    }
    for name, (path, digest) in expected.items():
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f"locked input changed: {name}")
    run_dir = root / "runs/audits" / args.run_tag
    config = {
        "status": "audit_only" if args.audit_only else "running",
        "threads": 1,
        "gpu_visible": False,
        "datasets": ["MNSol", "Solv@TUM", "dGsolvDB1"],
        "rule": "target labels are never anchors; MNSol anchors are restricted to non-test train/validation solvents",
        "input_sha256": {name: digest for name, (_, digest) in expected.items()},
        "target_values_read_for_provenance": False,
    }
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        comparable = lambda x: {k: v for k, v in x.items() if k != "status"}
        if comparable(previous) != comparable(config):
            raise RuntimeError("configuration changed after checkpoint")
    else:
        atomic_json(config_path, config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return

    frame, _, _ = load_frame(mnsol_path)
    mnsol_rows = []
    mnsol_summary = {}
    indices = np.arange(len(frame), dtype=int)
    for seed in SEEDS:
        split = group_random_split(frame["solvent"].tolist(), seed)
        test_idx = indices[split == "test"]
        available_idx = indices[split != "test"]
        by_solute: dict[str, list[int]] = {}
        for row in available_idx:
            by_solute.setdefault(frame.at[row, "solute"], []).append(int(row))
        eligible_targets = 0
        leakage = 0
        for target_row in test_idx:
            candidates = [row for row in by_solute.get(frame.at[target_row, "solute"], []) if row != target_row]
            eligible_targets += int(bool(candidates))
            for anchor_row in candidates:
                invalid = bool(
                    split[anchor_row] == "test"
                    or frame.at[anchor_row, "solvent"] == frame.at[target_row, "solvent"]
                    or anchor_row == target_row
                )
                leakage += int(invalid)
                mnsol_rows.append({
                    "seed": seed,
                    "target_row": int(target_row),
                    "target_solute": frame.at[target_row, "solute"],
                    "target_solvent": frame.at[target_row, "solvent"],
                    "anchor_row": int(anchor_row),
                    "anchor_solvent": frame.at[anchor_row, "solvent"],
                    "anchor_source_split": str(split[anchor_row]),
                    "availability_condition": "measured in a non-test solvent before target-solvent deployment",
                    "invalid_leakage": invalid,
                })
        mnsol_summary[str(seed)] = {
            "test_rows": int(len(test_idx)),
            "eligible_test_rows": int(eligible_targets),
            "coverage": float(eligible_targets / len(test_idx)),
            "anchor_pair_records": int(sum(row["seed"] == seed for row in mnsol_rows)),
            "leakage_records": int(leakage),
        }

    solvatum_structures = pd.read_csv(structures_path)
    solvatum_anchors = pd.read_csv(anchors_path)
    solvatum = solvatum_anchors.merge(
        solvatum_structures[["target", "external_id", "solute"]],
        on=["target", "external_id", "solute"],
        how="left",
        validate="many_to_one",
    )
    solvatum["target_solvent"] = solvatum["target"].map(
        {
            "hexadecane": "CCCCCCCCCCCCCCCC",
            "carbon_tetrachloride": "ClC(Cl)(Cl)Cl",
            "chloroform": "ClC(Cl)Cl",
        }
    )
    solvatum["invalid_leakage"] = (
        solvatum["anchor_solvent"].map(canonical).isin(TARGET_SOLVENTS)
        | (solvatum["anchor_solvent"].map(canonical) == solvatum["target_solvent"].map(canonical))
    )
    solvatum["availability_condition"] = "sealed non-target solvent measurement supplied before target-label unlock"

    mnsol_pairs = set(zip(frame["solute"], frame["solvent"]))
    dg_structure = pd.read_csv(dg_path, usecols=STRUCTURE_COLUMNS)
    dg = independent_structure(dg_structure, mnsol_pairs)
    dg_rows = []
    for _, group in dg.groupby("solute", sort=True):
        if len(group) < 2:
            continue
        records = group.to_dict("records")
        for target in records:
            for anchor in records:
                if target["source_index"] == anchor["source_index"]:
                    continue
                dg_rows.append({
                    "target_source_index": int(target["source_index"]),
                    "target_solute": target["solute"],
                    "target_solvent": target["solvent"],
                    "target_source": target["Source_all"],
                    "anchor_source_index": int(anchor["source_index"]),
                    "anchor_solvent": anchor["solvent"],
                    "anchor_source": anchor["Source_all"],
                    "availability_condition": "same external compilation; anchor measurement must be declared available at inference",
                    "invalid_leakage": bool(target["source_index"] == anchor["source_index"]),
                })

    marker = run_dir / "injected_failure_seen.txt"
    if args.fault_before_write and not marker.exists():
        atomic_json(marker.with_suffix(".json"), {"exit_code": 42, "artifacts_written": False})
        raise SystemExit(42)
    mnsol_path_out = run_dir / "mnsol_anchor_provenance.csv"
    solvatum_path_out = run_dir / "solvatum_anchor_provenance.csv"
    dg_path_out = run_dir / "dgsolvdb1_anchor_provenance.csv"
    atomic_csv(mnsol_path_out, pd.DataFrame(mnsol_rows))
    atomic_csv(solvatum_path_out, solvatum)
    atomic_csv(dg_path_out, pd.DataFrame(dg_rows))
    summary = {
        **config,
        "status": "complete",
        "mnsol": mnsol_summary,
        "mnsol_all_leakage_records": int(sum(x["leakage_records"] for x in mnsol_summary.values())),
        "solvatum_anchor_records": int(len(solvatum)),
        "solvatum_leakage_records": int(solvatum["invalid_leakage"].sum()),
        "dgsolvdb1_anchor_records": int(len(dg_rows)),
        "dgsolvdb1_leakage_records": int(sum(row["invalid_leakage"] for row in dg_rows)),
        "availability_boundary": {
            "MNSol": "anchors are fit-split labels only; no test-solvent label is used",
            "Solv@TUM": "anchors are sealed measurements in non-target solvents",
            "dGsolvDB1": "anchors come from the external compilation itself; valid only for measurement-conditioned deployment, not unconditional prediction",
        },
        "artifact_sha256": {
            "mnsol": sha256(mnsol_path_out),
            "solvatum": sha256(solvatum_path_out),
            "dgsolvdb1": sha256(dg_path_out),
        },
    }
    atomic_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_features import SOURCE_SHA256, atomic_json, canonical, sha256


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
DATA_RELATIVE = Path("data/raw/dgsolvdb1.csv")
DATA_SHA256 = "f87471ba3adfa67f31e78d451f7b775e804b88011b34cc4bbf5d345ea38a873f"
COMMIT = "ea9ca4eb87bed00df1d8243c8ea0badaa26bdf34"
STRUCTURE_COLUMNS = ["Solute SMILES", "Solvent SMILES", "Source_all"]
EXCLUDED_SOURCE_PATTERN = r"CompSol|FreeSolv|Minnesota"


def summarize(frame: pd.DataFrame, mnsol_pairs: set[tuple[str, str]]) -> dict[str, object]:
    source = frame["Source_all"].astype(str)
    independent = frame.loc[~source.str.contains(EXCLUDED_SOURCE_PATTERN, case=False, regex=True)].copy()
    independent["solute"] = independent["Solute SMILES"].map(canonical)
    independent["solvent"] = independent["Solvent SMILES"].map(canonical)
    independent = independent.dropna(subset=["solute", "solvent"])
    independent = independent.loc[
        ~pd.Series(list(zip(independent["solute"], independent["solvent"])), index=independent.index).isin(mnsol_pairs)
    ].drop_duplicates(["solute", "solvent"])
    solvent_count = independent.groupby("solute")["solvent"].transform("nunique")
    eligible = independent.loc[solvent_count >= 2]
    reference_ids = source.str.extractall(r"Ref\.\s*(AA\d+)")[0].nunique()
    result = {
        "raw_rows": int(len(frame)),
        "source_independent_nonoverlap_rows": int(len(independent)),
        "unique_solutes": int(independent["solute"].nunique()),
        "unique_solvents": int(independent["solvent"].nunique()),
        "unique_reference_ids_raw": int(reference_ids),
        "anchor_eligible_rows": int(len(eligible)),
        "anchor_eligible_solutes": int(eligible["solute"].nunique()),
        "anchor_coverage": float(len(eligible) / len(independent)) if len(independent) else 0.0,
        "max_solvents_per_solute": int(independent.groupby("solute")["solvent"].nunique().max()) if len(independent) else 0,
    }
    result["promotion_gate"] = bool(
        result["source_independent_nonoverlap_rows"] >= 1000
        and result["unique_solutes"] >= 250
        and result["unique_solvents"] >= 20
        and result["anchor_coverage"] >= 0.70
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Target-blind dGsolvDB1 anchor coverage audit.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-tag", default="dgsolvdb1_anchor_coverage_v1")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-before-write", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.root.resolve()
    if root != EXPECTED_ROOT:
        raise ValueError("unexpected root")
    data_path = root / DATA_RELATIVE
    mnsol_path = root / "data/raw/mnsol.csv"
    if sha256(data_path) != DATA_SHA256 or sha256(mnsol_path) != SOURCE_SHA256:
        raise RuntimeError("locked data changed")
    run = root / "runs/external_audits" / args.run_tag
    config = {
        "status": "AUDIT_PASS" if args.audit_only else "RUNNING",
        "dataset_commit": COMMIT,
        "dataset_sha256": DATA_SHA256,
        "mnsol_sha256": SOURCE_SHA256,
        "columns_read": STRUCTURE_COLUMNS,
        "target_columns_read": [],
        "excluded_source_pattern": EXCLUDED_SOURCE_PATTERN,
        "gate": ">=1000 rows, >=250 solutes, >=20 solvents, >=70% anchor coverage",
        "threads": 1,
        "gpu_visible": False,
    }
    config_path = run / "config.json"
    if config_path.is_file() and {
        k: v for k, v in json.loads(config_path.read_text(encoding="utf-8")).items() if k != "status"
    } != {k: v for k, v in config.items() if k != "status"}:
        raise RuntimeError("configuration changed")
    atomic_json(config_path, config)
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    report_path = run / "report.json"
    if report_path.is_file():
        print(report_path.read_text(encoding="utf-8"))
        return
    frame = pd.read_csv(data_path, usecols=STRUCTURE_COLUMNS)
    mnsol = pd.read_csv(mnsol_path, usecols=["SMILES1", "SMILES2"])
    mnsol_pairs = {
        (solute, solvent)
        for solute, solvent in zip(mnsol["SMILES1"].map(canonical), mnsol["SMILES2"].map(canonical))
        if solute is not None and solvent is not None
    }
    report = {**config, **summarize(frame, mnsol_pairs), "status": "COMPLETE"}
    if args.fault_before_write and not (run / "fault_seen.json").is_file():
        atomic_json(run / "fault_seen.json", {"exit_code": 42, "report_written": False})
        raise SystemExit(42)
    atomic_json(report_path, report)
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

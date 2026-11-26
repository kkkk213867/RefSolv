from __future__ import annotations

from runtime_paths import read_sdf

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
from rdkit import Chem


EXPECTED_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SDF_SHA256 = "4ed8236e81a11030ebc09a8be0110b594afe8e235d8d27a9a05040982ccfe198"
EXPECTED_WORKBOOK_SHA256 = "a68bb5ba4f120846f8250cb79f18afd6439cebba4e7d418f2e54ba38919d91b7"
R_KCAL = 1.98720425864083e-3
TEMPERATURE_K = 298.15
LOGK_TO_DG = -R_KCAL * TEMPERATURE_K * 2.302585092994046
LOGK_PATTERN = re.compile(r"^logK \((.+)\)$")
TARGETS = {
    "hexadecane": {
        "property": "logK (HEXADECANE)",
        "solvent_smiles": "CCCCCCCCCCCCCCCC",
    },
    "carbon_tetrachloride": {
        "property": "logK (CARBON TETRACHLORIDE)",
        "solvent_smiles": "ClC(Cl)(Cl)Cl",
    },
    "chloroform": {
        "property": "logK (CHLOROFORM)",
        "solvent_smiles": "ClC(Cl)Cl",
    },
}
ALLOWED_ATOMIC_NUMBERS = {6, 7, 8, 9, 15, 16, 17, 35, 53}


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


def canonical(value: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(value))
    return None if molecule is None else canonical_molecule(molecule)


def normalize_name(value: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", str(value).upper())


def eligible_solute(molecule: Chem.Mol) -> bool:
    stripped = Chem.RemoveHs(molecule)
    if Chem.GetFormalCharge(stripped) != 0 or stripped.GetNumHeavyAtoms() < 2:
        return False
    return all(
        atom.GetAtomicNum() in ALLOWED_ATOMIC_NUMBERS for atom in stripped.GetAtoms()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-structures", action="store_true")
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = args.repo_root.resolve()
    if root != EXPECTED_ROOT:
        raise SystemExit(f"Refusing unexpected repository root: {root}")
    sdf_path = root / "data/raw/solvatum.sdf"
    workbook = root / "data/raw/CombiSolv-Exp.xlsx"
    if sha256(sdf_path) != EXPECTED_SDF_SHA256 or sha256(workbook) != EXPECTED_WORKBOOK_SHA256:
        raise RuntimeError("source artifact hash changed")
    output_dir = root / "data/processed/solvatum"
    manifest = {
        "status": "audit_only" if args.audit_only else "running",
        "device": "cpu",
        "threads": 1,
        "targets": TARGETS,
        "temperature_k": TEMPERATURE_K,
        "logk_to_dg_kcal_mol": LOGK_TO_DG,
        "target_logk_values_read": False,
        "target_selection_frozen_before_label_access": True,
        "exact_target_pair_overlap_allowed": False,
    }
    atomic_json(output_dir / "manifest.json", manifest)
    if args.audit_only:
        print(json.dumps(manifest, indent=2))
        return

    supplier = read_sdf(sdf_path)
    molecules = [molecule for molecule in supplier if molecule is not None]
    name_to_solvent: dict[str, str] = {}
    for molecule in molecules:
        if molecule.HasProp("Name"):
            name_to_solvent.setdefault(
                normalize_name(molecule.GetProp("Name")), canonical_molecule(molecule)
            )
    marker = output_dir / "injected_structure_failure_seen.txt"
    if args.fault_after_structures and not marker.exists():
        marker.write_text(f"molecules={len(molecules)}\n", encoding="utf-8")
        raise SystemExit(42)

    combi = pd.read_excel(
        workbook,
        sheet_name="data",
        usecols=["smiles_solvent", "smiles_solute"],
        engine="openpyxl",
    )
    combi["solvent"] = combi["smiles_solvent"].map(canonical)
    combi["solute"] = combi["smiles_solute"].map(canonical)
    combi_pairs = set(
        zip(
            combi.dropna(subset=["solvent", "solute"])["solvent"],
            combi.dropna(subset=["solvent", "solute"])["solute"],
        )
    )

    target_property_names = {specification["property"] for specification in TARGETS.values()}
    structures: list[dict[str, object]] = []
    anchors: list[dict[str, object]] = []
    excluded_overlap = {target: 0 for target in TARGETS}
    excluded_structure = {target: 0 for target in TARGETS}
    for molecule in molecules:
        property_names = set(molecule.GetPropNames())
        solute = canonical_molecule(molecule)
        record_name = molecule.GetProp("Name") if molecule.HasProp("Name") else ""
        for target, specification in TARGETS.items():
            target_property = specification["property"]
            target_solvent = specification["solvent_smiles"]
            if target_property not in property_names:
                continue
            if (target_solvent, solute) in combi_pairs:
                excluded_overlap[target] += 1
                continue
            if not eligible_solute(molecule):
                excluded_structure[target] += 1
                continue
            external_id = f"{target}_{len(structures):05d}"
            row_anchors = []
            for property_name in sorted(property_names):
                match = LOGK_PATTERN.match(property_name)
                if match is None or property_name in target_property_names:
                    continue
                anchor_name = match.group(1)
                anchor_solvent = name_to_solvent.get(normalize_name(anchor_name))
                if anchor_solvent is None or anchor_solvent == target_solvent:
                    continue
                logk_value = float(molecule.GetProp(property_name))
                row_anchors.append(
                    {
                        "target": target,
                        "external_id": external_id,
                        "solute": solute,
                        "anchor_solvent": anchor_solvent,
                        "anchor_name": anchor_name,
                        "anchor_dg_kcal_mol": LOGK_TO_DG * logk_value,
                    }
                )
            distinct_solvents = len({row["anchor_solvent"] for row in row_anchors})
            structures.append(
                {
                    "target": target,
                    "external_id": external_id,
                    "solute": solute,
                    "record_name": record_name,
                    "anchor_measurements": len(row_anchors),
                    "distinct_anchor_solvents": distinct_solvents,
                }
            )
            anchors.extend(row_anchors)

    structures_frame = pd.DataFrame(structures)
    anchors_frame = pd.DataFrame(anchors).drop_duplicates(
        ["target", "external_id", "anchor_solvent", "anchor_dg_kcal_mol"]
    )
    structures_path = output_dir / "blind_target_structures.csv"
    anchors_path = output_dir / "blind_non_target_anchors.csv"
    atomic_csv(structures_path, structures_frame)
    atomic_csv(anchors_path, anchors_frame)
    target_summary = {}
    for target in TARGETS:
        selected = structures_frame["target"] == target
        selected_ids = set(structures_frame.loc[selected, "external_id"])
        target_summary[target] = {
            "external_rows": int(selected.sum()),
            "external_with_anchor": int(
                (structures_frame.loc[selected, "anchor_measurements"] > 0).sum()
            ),
            "external_with_at_least_3_anchor_solvents": int(
                (structures_frame.loc[selected, "distinct_anchor_solvents"] >= 3).sum()
            ),
            "anchor_rows": int(anchors_frame["external_id"].isin(selected_ids).sum()),
            "excluded_exact_target_pair_overlap": excluded_overlap[target],
            "excluded_ineligible_structure": excluded_structure[target],
        }
    result = {
        **manifest,
        "status": "sealed_complete",
        "structure_rows": len(structures_frame),
        "anchor_rows": len(anchors_frame),
        "target_summary": target_summary,
        "structures_sha256": sha256(structures_path),
        "anchors_sha256": sha256(anchors_path),
        "target_logk_values_read": False,
    }
    atomic_json(output_dir / "sealed_manifest.json", result)
    atomic_json(output_dir / "manifest.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

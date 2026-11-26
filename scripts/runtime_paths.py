"""Constrain user-supplied run identifiers to single directory components."""
import re


def validate_identifiers(args):
    for name in ("run_tag", "embedding_run_tag", "output_prefix", "run_template"):
        value = getattr(args, name, None)
        if value is None:
            continue
        probe = value.replace("{seed}", "47")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", probe):
            raise SystemExit(f"Invalid {name}: use a single alphanumeric directory name")


def read_sdf(path):
    """Use a binary stream so RDKit also accepts Unicode filesystem paths."""
    from pathlib import Path
    from rdkit import Chem
    with Path(path).open("rb") as stream:
        yield from Chem.ForwardSDMolSupplier(stream, removeHs=False)


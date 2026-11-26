"""Check frozen predictions by exact hash or matching identities and numeric values."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def verify_frozen(root, path, reference, original_sha256):
    actual_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual_sha256 == original_sha256:
        return True
    # CSV byte hashes can differ after equivalent floating-point serialization.
    # The public reference excludes chemical structures and experimental labels.
    expected = pd.read_csv(Path(root) / "results/predictions" / reference)
    current = pd.read_csv(path)
    if len(expected) != len(current) or not {"external_id", "target"} <= set(expected):
        return False
    for column in expected.columns:
        if column not in current:
            return False
        if pd.api.types.is_numeric_dtype(expected[column]):
            if not np.allclose(current[column], expected[column], rtol=1e-7, atol=1e-7, equal_nan=True):
                return False
        elif not current[column].fillna("").equals(expected[column].fillna("")):
            return False
    config = Path(path).parent / "frozen_config.json"
    if not config.is_file():
        return False
    recorded = json.loads(config.read_text())
    return (recorded.get("prediction_sha256") == actual_sha256
            and recorded.get("status") in {"frozen_complete", "complete"})


"""Count MNSol endpoint pairs and reference coverage without fitting models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from anchor_baselines import load_frame
from core_features import SOURCE_SHA256, group_random_split, sha256


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/mnsol.csv"
assert sha256(SOURCE) == SOURCE_SHA256
frame, _, _ = load_frame(SOURCE)
assert len(frame) == 2486
endpoint = frame["is_relative"].to_numpy(dtype=int)
solutes = frame["solute"].to_numpy()
all_rows = np.arange(len(frame))


def count(query, reference):
    by_solute = {}
    for a in reference:
        by_solute.setdefault(solutes[a], []).append(int(a))
    matrix = np.zeros((2, 2), dtype=int)
    coverage = np.zeros(2, dtype=int)
    query_counts = np.bincount(endpoint[query], minlength=2).tolist()
    both = np.zeros(2, dtype=int)
    for t in query:
        anchors = [a for a in by_solute.get(solutes[t], []) if a != t]
        if any(endpoint[a] == endpoint[t] for a in anchors):
            coverage[endpoint[t]] += 1
        if anchors:
            both[endpoint[t]] += 1
        for a in anchors:
            matrix[endpoint[t], endpoint[a]] += 1
    return {"pairs": {f"{q}-{a}": int(matrix[q, a]) for q in range(2) for a in range(2)},
            "query_counts": {"absolute": query_counts[0], "relative": query_counts[1]},
            "coverage_original": {"absolute": int(both[0]), "relative": int(both[1])},
            "coverage_matched": {"absolute": int(coverage[0]), "relative": int(coverage[1])}}


output = {"source_sha256": sha256(SOURCE), "all_rows_endpoint": {"absolute": int((endpoint == 0).sum()),
          "relative": int((endpoint == 1).sum())}, "splits": {}}
for seed in [47, 71, 97, 113, 131]:
    labels = group_random_split(frame["solvent"].tolist(), seed)
    train, valid, test = (all_rows[labels == x] for x in ("train", "val", "test"))
    fit = all_rows[labels != "test"]
    output["splits"][str(seed)] = {
        "train_pairs": count(train, train), "validation_references": count(valid, train),
        "final_fit_pairs": count(fit, fit), "test_references": count(test, fit)}
print(json.dumps(output, indent=2))

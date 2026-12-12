"""Checks of saved scientific evidence and operational safety, without retraining models."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_frozen_reference_availability():
    for seed in (47, 71, 97, 113, 131):
        split = pd.read_csv(ROOT / f"splits/mnsol_seed{seed}.csv").set_index("row_index")["split"]
        pairs = pd.read_csv(ROOT / f"splits/mnsol_references_seed{seed}.csv.gz")
        assert len(split) == 2486 and split.index.is_unique
        assert not (pairs.query_row == pairs.reference_row).any()
        for stage, group in pairs.groupby("stage"):
            query_split = "train" if stage == "training" else "val" if stage == "validation" else "test"
            assert (split.loc[group.query_row].to_numpy() == query_split).all()
            allowed = {"train", "val"} if stage == "test" else {"train"}
            assert set(split.loc[group.reference_row]) <= allowed
            assert np.allclose(group.groupby("query_row").sample_weight.sum(), 1)


def test_mnsol_endpoint_consistency_and_strict_outputs():
    registry = pd.read_csv(ROOT / "splits/mnsol_endpoint_registry.csv").set_index("row_index")
    assert len(registry) == 2486 and registry.index.is_unique
    assert registry.endpoint_flag.value_counts().to_dict() == {0: 2369, 1: 117}
    grouped = registry.groupby("solute_cluster").endpoint_flag.nunique()
    assert len(grouped) == 427 and grouped.max() == 1
    recorded = pd.read_csv(ROOT / "results/tables/endpoint_matched_mnsol/pair_counts.csv")
    names = {"training": "train_pairs", "validation": "validation_references", "test": "test_references"}
    for seed in (47, 71, 97, 113, 131):
        pairs = pd.read_csv(ROOT / f"splits/mnsol_references_seed{seed}.csv.gz")
        flags_q = registry.loc[pairs.query_row, "endpoint_flag"].to_numpy()
        flags_a = registry.loc[pairs.reference_row, "endpoint_flag"].to_numpy()
        assert (flags_q == flags_a).all()
        assert (registry.loc[pairs.query_row, "solute_cluster"].to_numpy() ==
                registry.loc[pairs.reference_row, "solute_cluster"].to_numpy()).all()
        for source_stage, table_stage in names.items():
            stage = pairs.stage.eq(source_stage).to_numpy()
            record = recorded[(recorded.seed == seed) & (recorded.stage == table_stage)].iloc[0]
            assert int(np.sum(stage & (flags_q == 0) & (flags_a == 0))) == record.absolute_absolute
            assert int(np.sum(stage & (flags_q == 1) & (flags_a == 1))) == record.relative_relative
            assert record.absolute_relative == record.relative_absolute == 0
        tag = f"endpoint_abs_seed{seed}_20261209"
        predictions = pd.read_csv(ROOT / f"results/predictions/endpoint_matched_mnsol/{tag}/predictions.csv.gz")
        assert set(registry.loc[predictions.row_index, "endpoint_flag"]) == {0}
        masks = [predictions[f"{name}_eligible"].to_numpy(dtype=bool)
                 for name in ("anchordelta", "direct_condition", "solvmate_adapted", "analytic_transport")]
        assert all(np.array_equal(masks[0], mask) for mask in masks[1:])
        metrics = json.loads((ROOT / f"results/records/endpoint_matched_mnsol/{tag}/metrics.json").read_text())
        assert metrics["status"] == "complete" and metrics["endpoint_assertion"] is True
        assert masks[0].sum() == metrics["methods"]["anchordelta"]["eligible_rows"]


def test_saved_records_and_error_budget():
    from verify_results import verify_records
    result = verify_records()
    assert result["validation_decisions_verified"] == 20


def test_principal_oof_archives_match_splits_and_frozen_comparators():
    from verify_oof_results import verify_saved
    result = verify_saved()
    assert result["oof_split_records_verified"] == 10
    assert result["solvgnn_extended_folds_verified"] == 17


def test_published_predictions_do_not_redistribute_measurements():
    forbidden = {"target_dg_kcal_mol", "anchor_dg_kcal_mol", "y_true", "experimental", "solute", "solvent", "record_name"}
    for path in (ROOT / "results/predictions").rglob("*.csv.gz"):
        frame = pd.read_csv(path)
        assert not set(frame.columns) & forbidden, path
        if "target" in frame:
            assert not pd.api.types.is_numeric_dtype(frame.target), path


def test_gpu_identity_check_rejects_wrong_device(monkeypatch):
    import gpu_safety
    class Response:
        stdout = "GPU-unexpected, 40000, 0, Default\n"
    monkeypatch.setattr(gpu_safety.subprocess, "run", lambda *a, **k: Response())
    with pytest.raises(RuntimeError, match="identity"):
        gpu_safety.preflight(0, "GPU-explicitly-requested", 10000)


def invoke(arguments, timeout=20):
    return subprocess.run([sys.executable, str(ROOT / "scripts/safe_run.py"),
                           "--threads", "1", *arguments], cwd=ROOT,
                          capture_output=True, text=True, timeout=timeout)


def test_timeout_and_checkpoint_resume():
    tag = "test_" + uuid.uuid4().hex[:12]
    first = invoke(["--timeout", "10", "--", "runtime_smoke_job.py", "--run-tag", tag, "--fault-after-step", "1"])
    assert first.returncode == 42, first.stdout + first.stderr
    state = ROOT / "runs/runtime_smoke" / tag / "state.json"
    checkpoint = json.loads(state.read_text())
    assert checkpoint["completed_steps"] == 1 and not checkpoint["gpu_visible"]
    timed = invoke(["--timeout", "0.3", "--", "runtime_smoke_job.py", "--run-tag", tag, "--sleep", "5"])
    assert timed.returncode == 124, timed.stdout + timed.stderr
    assert json.loads(state.read_text()) == checkpoint
    final = invoke(["--timeout", "10", "--", "runtime_smoke_job.py", "--run-tag", tag])
    assert final.returncode == 0, final.stdout + final.stderr
    assert json.loads(state.read_text())["completed_steps"] == 3


def test_run_identifiers_cannot_escape_output_root():
    from runtime_paths import validate_identifiers
    from argparse import Namespace
    with pytest.raises(SystemExit):
        validate_identifiers(Namespace(run_tag="../../unrelated_directory"))


def test_frozen_reference_rejects_changed_query_or_prediction(tmp_path):
    from frozen_reference import verify_frozen
    import hashlib
    directory = tmp_path / "results/predictions"
    directory.mkdir(parents=True)
    frame = pd.DataFrame({"external_id": ["query_1"], "target": ["target_A"], "ensemble_prediction": [0.123456]})
    frame.to_csv(directory / "reference.csv.gz", index=False, compression="gzip")
    current = tmp_path / "current.csv"
    frame.to_csv(current, index=False)
    config = tmp_path / "frozen_config.json"
    def record():
        config.write_text(json.dumps({"status": "frozen_complete",
                                     "prediction_sha256": hashlib.sha256(current.read_bytes()).hexdigest()}))
    record()
    assert verify_frozen(tmp_path, current, "reference.csv.gz", "different_serialization_hash")
    frame.loc[0, "ensemble_prediction"] += 0.01
    frame.to_csv(current, index=False)
    record()
    assert not verify_frozen(tmp_path, current, "reference.csv.gz", "different_serialization_hash")
    frame.loc[0, "ensemble_prediction"] = 0.123456
    frame.loc[0, "external_id"] = "different_query"
    frame.to_csv(current, index=False)
    record()
    assert not verify_frozen(tmp_path, current, "reference.csv.gz", "different_serialization_hash")


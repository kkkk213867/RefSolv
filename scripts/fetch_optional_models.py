"""Acquire optional weights into ignored folders with fixed revision/hash checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "chemfm": {"repo_id": "ChemFM/ChemFM-1B", "revision": "f99dc2e89726539bb9cf31b2e2b4360650bac6a8",
               "directory": "external/models/ChemFM-1B", "weight": "model.safetensors",
               "sha256": "24686705d779db6876acc09c81d64d432262ef8b5dbfccc385212587079ce419",
               "patterns": ["*.json", "*.model", "*.safetensors", "*.txt", "tokenizer*"]},
    "unimol2": {"repo_id": "dptech/Uni-Mol2", "revision": "bf37d253c0f5ac61f468137eb00059978a104ff0",
                "directory": "assets/unimol2", "weight": "modelzoo/84M/checkpoint.pt",
                "sha256": "5b9241630f1cf0b173fb06d1e76096e5daf5f91c3e51b066ba69524dafe60e35",
                "patterns": ["modelzoo/84M/checkpoint.pt"]},
    "chemeleon": {"url": "https://zenodo.org/records/15460715/files/chemeleon_mp.pt",
                  "directory": "assets/chemeleon", "weight": "chemeleon_mp.pt",
                  "md5": "6a80b54fdb7de37ef0374d302f01e8ce"},
}


def digest(path, kind="sha256"):
    result = hashlib.new(kind)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--fault-after-metadata", action="store_true")
    args = parser.parse_args()
    spec = MODELS[args.model]
    if args.audit_only:
        print(json.dumps(spec, indent=2))
        return
    state_directory = ROOT / "runs/assets" / ("chemfm_1b" if args.model == "chemfm" else args.model)
    state_directory.mkdir(parents=True, exist_ok=True)
    state = {"status": "metadata_ready", "metadata": {"revision": spec.get("revision")}}
    state_path = state_directory / "fetch_state.json"
    state_path.write_text(json.dumps(state, indent=2))
    marker = state_directory / "injected_failure.txt"
    if args.fault_after_metadata and not marker.exists():
        marker.write_text("Deliberate one-time failure before weight download\n")
        raise SystemExit(42)
    directory = ROOT / spec["directory"]
    weight = directory / spec["weight"]
    kind = "sha256" if "sha256" in spec else "md5"
    expected = spec[kind]
    if not weight.exists() or digest(weight, kind) != expected:
        directory.mkdir(parents=True, exist_ok=True)
        if "repo_id" in spec:
            from huggingface_hub import snapshot_download
            endpoints = [os.environ["HF_ENDPOINT"]] if "HF_ENDPOINT" in os.environ else ["https://hf-mirror.com", "https://huggingface.co"]
            for index, endpoint in enumerate(endpoints):
                try:
                    snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"],
                                      local_dir=str(directory), cache_dir=str(ROOT / ".cache/huggingface"),
                                      allow_patterns=spec["patterns"], endpoint=endpoint, max_workers=2)
                    break
                except Exception:
                    if index + 1 == len(endpoints):
                        raise
        else:
            import requests
            temporary = weight.with_suffix(".part")
            deadline = time.monotonic() + 600
            size = 0
            with requests.get(spec["url"], timeout=(10, 30), stream=True) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        size += len(block)
                        if size > 100_000_000 or time.monotonic() > deadline:
                            raise RuntimeError("Weight acquisition exceeded its bounded budget")
                        handle.write(block)
            os.replace(temporary, weight)
    if digest(weight, kind) != expected:
        raise RuntimeError("Optional model weight does not match the experimental source")
    state["status"] = "complete"
    state["verified_weight_hash"] = expected
    state_path.write_text(json.dumps(state, indent=2))
    print(f"Verified {args.model} weights")


if __name__ == "__main__":
    main()


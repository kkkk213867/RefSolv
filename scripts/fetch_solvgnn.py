"""Fetch pinned SolvGNN source and its released settings, excluding model checkpoints."""
import json
import os
from pathlib import Path
import requests
from upstream_source import git_blob_sha1, verify_solvgnn

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads((ROOT / "configs/solvgnn_source.json").read_text())
    directory = ROOT / "external/solvgnn"
    for item in config["files"]:
        path = directory / item["path"]
        if path.exists() and git_blob_sha1(path.read_bytes()) == item["git_blob_sha1"]:
            continue
        url = f"https://raw.githubusercontent.com/lowkc/solv_gnn/{config['commit']}/{item['path']}"
        response = requests.get(url, timeout=(10, 30))
        response.raise_for_status()
        if len(response.content) > 200_000 or git_blob_sha1(response.content) != item["git_blob_sha1"]:
            raise RuntimeError(f"Upstream file differs from pinned Git blob: {item['path']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(response.content)
        os.replace(temporary, path)
    print("Verified SolvGNN source", verify_solvgnn(directory))


if __name__ == "__main__":
    main()


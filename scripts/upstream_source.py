"""Verify optional upstream source files without including their Git history or weights."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_blob_sha1(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_solvgnn(directory):
    lock = json.loads((ROOT / "configs/solvgnn_source.json").read_text())
    for item in lock["files"]:
        path = Path(directory) / item["path"]
        if not path.is_file() or git_blob_sha1(path.read_bytes()) != item["git_blob_sha1"]:
            raise RuntimeError(f"Missing or modified upstream SolvGNN source: {item['path']}")
    return lock["commit"]


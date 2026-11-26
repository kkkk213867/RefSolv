"""Portable helpers for the optional Chemprop comparator."""
import hashlib
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
CHEMPROP=Path(os.environ.get("REFSOLV_CHEMPROP", shutil.which("chemprop") or str(ROOT/".venv/bin/chemprop")))
CHEMELEON_SOURCE=Path(os.environ.get("REFSOLV_CHEMELEON_WEIGHTS", str(ROOT/"assets/chemeleon/chemeleon_mp.pt")))
CHEMELEON_MD5="6a80b54fdb7de37ef0374d302f01e8ce"

def file_md5(path):
    with Path(path).open("rb") as f:
        digest=hashlib.md5()
        for part in iter(lambda:f.read(1024*1024),b""):digest.update(part)
    return digest.hexdigest()

def checkpoint_under(path):
    files=sorted(Path(path).rglob("*.ckpt"),key=lambda item:item.stat().st_mtime)
    if not files:raise FileNotFoundError(f"no Chemprop checkpoint under {path}")
    best=[p for p in files if p.name.startswith("best-")]
    return best[-1] if best else files[-1]

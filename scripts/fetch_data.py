"""Fetch exact source bytes; download only the needed member of the SolProp ZIP."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as handle:
        value = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class RemoteZip(io.RawIOBase):
    """Seekable HTTP ranges with bounded responses; never silently fetch the full archive."""

    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.position = 0
        self.deadline = time.monotonic() + 120
        with self.session.get(url, headers={"Range": "bytes=-65536"},
                              timeout=(10, 30), stream=True) as response:
            if response.status_code != 206:
                raise RuntimeError("Server does not support ranges; use --import-file for the extracted workbook")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise RuntimeError("Missing HTTP range identity")
            self.tail_start, last, self.length = map(int, match.groups())
            self.tail = response.raw.read(last - self.tail_start + 2)
            if len(self.tail) != last - self.tail_start + 1:
                raise RuntimeError("Incomplete ZIP directory range")

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (
            self.position + offset if whence == 1 else self.length + offset)
        if self.position < 0 or self.position > self.length:
            raise ValueError("ZIP seek outside archive")
        return self.position

    def read(self, size=-1):
        if time.monotonic() > self.deadline:
            raise TimeoutError("ZIP member download exceeded 120 seconds")
        size = self.length - self.position if size < 0 else min(size, self.length - self.position)
        if size == 0:
            return b""
        if size > 5_000_000:
            raise RuntimeError("Requested ZIP range is larger than the permitted member")
        start = self.position
        if start >= self.tail_start:
            data = self.tail[start - self.tail_start:start - self.tail_start + size]
        else:
            with self.session.get(self.url, headers={"Range": f"bytes={start}-{start + size - 1}"},
                                  timeout=(10, 30), stream=True) as response:
                expected = f"bytes {start}-{start + size - 1}/{self.length}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise RuntimeError("Server returned a different ZIP range")
                data = response.raw.read(size + 1)
            if len(data) != size:
                raise RuntimeError("Incomplete ZIP member range")
        self.position += len(data)
        return data

    def close(self):
        self.session.close()
        super().close()


def download(spec, temporary):
    if "zip_member" in spec:
        with RemoteZip(spec["url"]) as remote:
            with zipfile.ZipFile(remote) as archive:
                member = archive.getinfo(spec["zip_member"])
                if member.file_size > 5_000_000:
                    raise RuntimeError("Unexpected workbook size")
                temporary.write_bytes(archive.read(member))
        return
    deadline = time.monotonic() + 120
    size = 0
    with requests.get(spec["url"], timeout=(10, 30), stream=True) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for block in response.iter_content(65536):
                size += len(block)
                if size > 5_000_000 or time.monotonic() > deadline:
                    raise RuntimeError("Source download exceeded its size/time budget")
                handle.write(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "mnsol", "solvatum", "dgsolvdb1", "combisolv"], required=True)
    parser.add_argument("--accept-source-terms", action="store_true",
                        help="Confirm that you have read and may use the linked original data terms")
    parser.add_argument("--import-file", type=Path,
                        help="Install an independently obtained exact source file after SHA-256 verification")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    sources = json.loads((ROOT / "configs/data_sources.json").read_text())
    selected = sources if args.dataset == "all" else {args.dataset: sources[args.dataset]}
    if args.import_file and len(selected) != 1:
        parser.error("--import-file requires a single dataset")
    if args.audit_only:
        print(json.dumps(selected, indent=2))
        return
    if not args.accept_source_terms:
        parser.error("Read docs/DATA.md and use --accept-source-terms; no data have been downloaded")
    directory = ROOT / "data/raw"
    directory.mkdir(parents=True, exist_ok=True)
    for name, spec in selected.items():
        destination = directory / spec["filename"]
        if destination.exists() and digest(destination) == spec["sha256"]:
            print(f"{name}: verified existing source")
            continue
        temporary = destination.with_suffix(destination.suffix + ".part")
        if args.import_file:
            if digest(args.import_file) != spec["sha256"]:
                raise RuntimeError(f"{name}: imported source hash mismatch")
            temporary.write_bytes(args.import_file.read_bytes())
        else:
            download(spec, temporary)
        if digest(temporary) != spec["sha256"]:
            raise RuntimeError(f"{name}: source hash mismatch; unverified .part file was not installed")
        os.replace(temporary, destination)
        print(f"{name}: verified and installed ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

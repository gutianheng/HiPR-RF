"""Stage the protocol's original MAT files, checking format, length and SHA256."""
import hashlib
import json
import os
from pathlib import Path
from shutil import disk_usage
import sys

import h5py

from fetch_member import extract_one, fetch_member
from storage_inventory import inventory


def check(path, size):
    if path.stat().st_size != size:
        raise IOError(f"Incomplete MAT: {path}")
    with h5py.File(path, "r") as h:
        channels = [h[f"RF{rx}_{iq}"] for rx in (0, 1) for iq in ("I", "Q")]
        if len({ch.shape for ch in channels}) != 1:
            raise ValueError(f"Nonaligned channels: {path}")
        for ch in channels:
            if ch.dtype.kind != "f" or ch.dtype.itemsize != 8:
                raise ValueError(f"Unexpected source dtype: {ch.dtype}")
            if ch.size < 300000:
                raise ValueError(f"Short record: {path}")
            _ = ch[0, 0], ch[0, -1]
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(local, shared=None):
    manifest = Path("archive-index.jsonl")
    expected = inventory(manifest)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    selected = [r for r in rows if r.get("name", "").endswith(".mat")
                and ("_D" not in r["name"] or "_D00_" in r["name"])]
    if len(selected) != expected["selected_mat"]:
        raise ValueError("Selected count differs from inventory")
    targets = [(local, 12 << 30)]
    if shared is not None:
        targets.append((shared, 5 << 30))
    for folder, _ in targets:
        folder.mkdir(parents=True, exist_ok=True)
    log = Path("record-sha256.jsonl")
    known = {row["name"]: row for row in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    for index, row in enumerate(selected, start=1):
        name = Path(row["name"]).name
        paths = [folder/name for folder, _ in targets] + [Path(name)]
        existing = next((p for p in paths if p.is_file()), None)
        if name in known and existing and known[name]["size"] == existing.stat().st_size:
            continue
        if not existing:
            folder = next((p for p, reserve in targets if disk_usage(p).free > row["size"] + reserve), None)
            if folder is None or disk_usage(Path.cwd()).free < row["packed"] + (3 << 30):
                raise OSError(f"Available disk cannot safely stage {name} ({index}/{len(selected)})")
            packed = Path(name + ".download.rar")
            temp = folder/(name + ".partial")
            fetch_member(row, packed)
            extract_one(packed, temp, row)
            digest = check(temp, row["size"])
            existing = folder/name
            os.replace(temp, existing)
            packed.unlink()
        else:
            digest = check(existing, row["size"])
        record = dict(name=name, path=str(existing.resolve()), size=row["size"], sha256=digest)
        with log.open("a") as target:
            print(json.dumps(record), file=target, flush=True)
            os.fsync(target.fileno())
        print(f"{index}/{len(selected)} {name} {digest}", flush=True)


if __name__ == "__main__":
    acquire(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else None)

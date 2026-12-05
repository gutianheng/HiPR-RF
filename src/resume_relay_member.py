"""Complete a partially relayed recording directly after the local connection closes."""
import fcntl
import json
import os
from pathlib import Path
from shutil import disk_usage
import time
from urllib.request import urlopen

from acquire import check
from fetch_member import extract_one, fetch_member

folder = Path("local-relay")
rows = {Path(row["name"]).name: row for row in map(json.loads, Path("archive-index.jsonl").read_text().splitlines())
        if row.get("name", "").endswith(".mat") and ("_D" not in row["name"] or "_D00_" in row["name"])}

def relay_available():
    try:
        with urlopen("http://127.0.0.1:17653/health", timeout=6) as response:
            return response.status == 204
    except OSError:
        return False

with Path(".local-relay.lock").open("a") as guard:
    while True:
        abandoned = any(
            time.time() - ledger.stat().st_mtime >= 120
            for ledger in folder.glob("*.mat.chunks")
            if ledger.with_suffix(".rar").is_file()
            and not (Path("raw") / ledger.name.removesuffix(".chunks")).exists()
        )
        if abandoned or not relay_available():
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                pass
        time.sleep(30)
    for chunks in folder.glob("*.mat.chunks"):
        name = chunks.name.removesuffix(".chunks")
        row = rows[name]
        archive = chunks.with_suffix(".rar")
        destination = Path("raw") / name
        if not archive.is_file() or destination.exists():
            continue
        if disk_usage(".").free <= row["size"] + row["packed"] + (14 << 30):
            raise OSError("Insufficient local disk space for resume")
        partial = folder / (name + ".partial")
        fetch_member(row, archive)
        extract_one(archive, partial, row)
        digest = check(partial, row["size"])
        try:
            os.link(partial, destination)
        except FileExistsError:
            if check(destination, row["size"]) != digest:
                raise ValueError("Existing recording content differs")
        receipt = dict(name=name, sha256=digest, packed=row["packed"])
        with (folder / "verified.jsonl").open("a") as log:
            print(json.dumps(receipt), file=log, flush=True)
            os.fsync(log.fileno())
        partial.unlink()
        archive.unlink()
        chunks.unlink()
        print("Resumed and verified", name, flush=True)

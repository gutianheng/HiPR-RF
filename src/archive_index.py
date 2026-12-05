"""Index remote RAR5 member headers without downloading their payloads."""
import json
import os
import struct
import threading
import time
import zlib
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

URL = "https://china.scidb.cn/download?fileId=c403fc76444e4b9989e4f3ff570f3b3d"
if os.environ.get("DRONERFA_SOURCE_FILE"):
    URL = Path(os.environ["DRONERFA_SOURCE_FILE"]).read_text().strip()
_lock = threading.Lock()
_retry_at = 0.0


def vint(buf, pos):
    value = 0
    for shift in range(0, 70, 7):
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("Invalid RAR5 variable-length integer")


@contextmanager
def open_range(session, start, count, attempt):
    global _retry_at
    while True:
        with _lock:
            wait = _retry_at - time.monotonic()
        if wait <= 0:
            break
        time.sleep(wait)
    with session.get(URL, headers={"Range": f"bytes={start}-{start + count - 1}",
                                  "Accept-Encoding": "identity"}, stream=True, timeout=(10, 35)) as reply:
        if reply.status_code == 429:
            header = reply.headers.get("Retry-After", "")
            cooldown = min(900, 60*2**attempt)
            if header.isdigit():
                cooldown = max(cooldown, int(header))
            elif header:
                try:
                    cooldown = max(cooldown, parsedate_to_datetime(header).timestamp()-time.time())
                except (ValueError, TypeError):
                    pass
            with _lock:
                _retry_at = max(_retry_at, time.monotonic()+cooldown)
            print(f"HTTP 429; cooling down {cooldown:.0f} seconds", flush=True)
        reply.raise_for_status()
        interval = reply.headers.get("Content-Range", "")
        if reply.status_code != 206 or not interval.startswith(f"bytes {start}-"):
            raise IOError(f"Unexpected range response {reply.status_code}")
        yield reply


def read_range(session, start, count):
    for attempt in range(5):
        try:
            with open_range(session, start, count, attempt) as reply:
                return reply.raw.read(count)
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def scan(out):
    rows = []
    if out.exists():
        rows = [json.loads(line) for line in out.read_text().splitlines()]
    start = rows[-1]["next"] if rows else 8
    if rows and rows[-1]["type"] == 5:
        return
    with requests.Session() as session, out.open("a", encoding="utf-8") as dest:
        if read_range(session, 0, 8) != b"Rar!\x1a\x07\x01\x00":
            raise ValueError("RAR5 signature missing")
        while True:
            buf = read_range(session, start, 4096)
            size, pos = vint(buf, 4)
            end = pos + size
            if end > len(buf):
                buf = read_range(session, start, end)
            if zlib.crc32(buf[4:end]) != struct.unpack_from("<I", buf)[0]:
                raise ValueError(f"Bad RAR header CRC at {start}")
            kind, pos = vint(buf, pos)
            flags, pos = vint(buf, pos)
            if flags & 1:
                _, pos = vint(buf, pos)
            packed = 0
            if flags & 2:
                packed, pos = vint(buf, pos)
            row = dict(type=kind, header=start, data=start+end, packed=packed, next=start+end+packed)
            if kind == 2:
                fflags, pos = vint(buf, pos)
                unpacked, pos = vint(buf, pos)
                _, pos = vint(buf, pos)
                pos += 4 * bool(fflags & 2) + 4 * bool(fflags & 4)
                compression, pos = vint(buf, pos)
                _, pos = vint(buf, pos)
                length, pos = vint(buf, pos)
                row.update(name=buf[pos:pos+length].decode("utf-8"), size=unpacked,
                           solid=bool(compression & 64), method=(compression >> 7) & 7)
            print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)
            if kind == 5:
                break
            start = row["next"]


if __name__ == "__main__":
    scan(Path("archive-index.jsonl"))

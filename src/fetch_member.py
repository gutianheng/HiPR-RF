"""Fetch an independent RAR5 member from the ScienceDB archive and verify it with libarchive."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from ftplib import FTP, all_errors
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import threading
import time

import requests
import urllib3
from archive_index import open_range, read_range

CHUNK = 8 * 1024**2
ARCHIVE_PREFIX_LENGTH = 29

CHUNK_READ_TIMEOUT = 120


def read_chunk(stream, count):
    """Bound the time spent on a trickling response while retaining complete blocks."""
    deadline = time.monotonic() + CHUNK_READ_TIMEOUT
    output = bytearray()
    read_available = getattr(stream, "read1", stream.read)
    while len(output) < count:
        part = read_available(min(64 * 1024, count - len(output)))
        if not part:
            raise IOError("Truncated archive range")
        if time.monotonic() >= deadline:
            raise TimeoutError("Archive range exceeded the per-block read limit")
        output.extend(part)
    return output



def fetch_http_spans(positions, header, size, persist):
    with requests.Session() as session:
        for _, span in groupby(enumerate(positions), key=lambda item: item[1] - CHUNK * item[0]):
            offsets = [position for _, position in span]
            end = min(size, offsets[-1] + CHUNK)
            done = 0
            for attempt in range(5):
                start = offsets[done]
                try:
                    with open_range(session, header + start, end - start, attempt) as reply:
                        expected = f"bytes {header + start}-{header + end - 1}"
                        if reply.headers["Content-Range"].split("/")[0] != expected:
                            raise IOError("Server did not honor the full member range")
                        while done < len(offsets):
                            position = offsets[done]
                            persist(position, read_chunk(reply.raw, min(CHUNK, size - position)))
                            done += 1
                        break
                except (requests.RequestException, urllib3.exceptions.HTTPError, IOError):
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)


def fetch_member(row, packed):
    if row.get("solid"):
        raise ValueError("This member depends on the preceding RAR dictionary")
    size = row["next"] - row["header"]
    offset = ARCHIVE_PREFIX_LENGTH
    ledger = packed.with_suffix(".chunks")
    starts = range(0, size, CHUNK)
    if ledger.exists() and packed.exists() and packed.stat().st_size >= offset + size:
        completed = set(int(p) for p in ledger.read_text().splitlines() if p.isdecimal())
    else:
        with requests.Session() as session:
            prefix = read_range(session, 0, offset)
        if len(prefix) != offset or not prefix.startswith(b"Rar!"):
            raise IOError("Invalid archive prefix")
        completed = set()
        ledger.write_text("")
        with packed.open("wb") as target:
            target.write(prefix)
            target.truncate(offset + size)
    with packed.open("r+b", buffering=0) as target, ledger.open("a") as progress:
        progress_lock = threading.Lock()
        def persist(pos, data):
            length = min(CHUNK, size - pos)
            if len(data) != length:
                raise IOError("Short member range")
            written = os.pwrite(target.fileno(), data, offset + pos)
            if written != length:
                raise IOError("Incomplete disk write")
            with progress_lock:
                os.fdatasync(target.fileno())
                print(pos, file=progress, flush=True)
                os.fsync(progress.fileno())
        def fetch_https(positions):
            fetch_http_spans(positions, row["header"], size, persist)
        todo = [p for p in starts if p not in completed]
        ftp_secret = os.environ.get("DRONERFA_FTP_FILE")
        workers = int(os.environ.get("DRONERFA_DOWNLOAD_WORKERS", "4"))
        def fetch_ftp(positions):
            user, password, name = json.loads(Path(ftp_secret).read_text())
            done = 0
            try:
                while done < len(positions):
                    pos = positions[done]
                    f = FTP(timeout=45)
                    try:
                        f.connect("ftp.scidb.cn", 2121)
                        f.login(user, password)
                        f.voidcmd("TYPE I")
                        sock = f.transfercmd("RETR " + name, rest=row["header"] + pos)
                        with sock, sock.makefile("rb") as stream:
                            while done < len(positions) and pos == positions[done]:
                                persist(pos, read_chunk(stream, min(CHUNK, size-pos)))
                                done += 1
                                pos += CHUNK
                    finally:
                        f.close()
            except all_errors as error:
                print(f"FTP transfer interrupted ({type(error).__name__}); continuing remaining ranges on HTTPS", flush=True)
                fetch_https(positions[done:])
        ftp_count = (len(todo)+workers)//(workers+1) if ftp_secret else 0
        http_positions = todo[ftp_count:]
        stride = max(1, (len(http_positions) + workers - 1)//workers)
        groups = [http_positions[i:i+stride] for i in range(0, len(http_positions), stride)]
        with ThreadPoolExecutor(max_workers=workers + int(bool(ftp_count))) as pool:
            ftp_task = pool.submit(fetch_ftp,todo[:ftp_count]) if ftp_count else None
            for _ in pool.map(fetch_https,groups):
                pass
            if ftp_task:
                ftp_task.result()
    # RAR5 end-of-archive block, with flags=0.
    with packed.open("r+b") as target:
        import zlib
        end = bytes.fromhex("03050000")
        target.seek(offset + size)
        target.write(zlib.crc32(end).to_bytes(4, "little") + end)
        target.truncate()


def extract_one(packed, output, row):
    lib = ct.CDLL("libarchive.so.13")
    ptr = ct.c_void_p
    lib.archive_read_new.restype = ptr
    reader = lib.archive_read_new()
    def checked(name, args, *values):
        func = getattr(lib, name)
        func.argtypes = [ptr, *args]
        status = func(reader, *values)
        if status < 0:
            lib.archive_error_string.argtypes = [ptr]
            lib.archive_error_string.restype = ct.c_char_p
            raise OSError(lib.archive_error_string(reader))
        return status
    try:
        checked("archive_read_support_format_rar5", [])
        checked("archive_read_open_filename", [ct.c_char_p, ct.c_size_t], os.fsencode(packed), 1 << 16)
        entry = ptr()
        checked("archive_read_next_header", [ct.POINTER(ptr)], ct.byref(entry))
        lib.archive_read_data.argtypes = [ptr, ptr, ct.c_size_t]
        lib.archive_read_data.restype = ct.c_ssize_t
        buffer = ct.create_string_buffer(1 << 20)
        with output.open("wb") as dest:
            while True:
                count = lib.archive_read_data(reader, buffer, len(buffer))
                if count < 0:
                    lib.archive_error_string.argtypes = [ptr]
                    lib.archive_error_string.restype = ct.c_char_p
                    raise OSError(lib.archive_error_string(reader))
                if count == 0:
                    break
                if dest.tell() + count > row["size"]:
                    raise IOError("Decompressed data exceeds advertised size")
                dest.write(buffer.raw[:count])
        if output.stat().st_size != row["size"]:
            raise IOError("Unpacked size mismatch")
    finally:
        checked("archive_read_free", [])


if __name__ == "__main__":
    index = Path("archive-index.jsonl")
    member = sys.argv[1]
    row = next(r for r in map(json.loads, index.read_text().splitlines()) if r.get("name") == member)
    dest = Path(member).name
    packed = Path(dest + ".member.rar")
    tmp = Path(dest + ".partial")
    fetch_member(row, packed)
    extract_one(packed, tmp, row)
    os.replace(tmp, dest)
    packed.unlink()
    print(dest, row["size"], flush=True)

"""Fetch future archive members using bounded FTP workers alongside the primary transfer."""
import os, json, time, zlib, threading, sys, fcntl
from ftplib import FTP
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import disk_usage
from fetch_member import extract_one, CHUNK, fetch_http_spans
from acquire import check
pool_size=int(sys.argv[1])
lock=open('.parallel-http.lock','a')
fcntl.flock(lock, fcntl.LOCK_EX)
folder=Path('http-parallel')
folder.mkdir(exist_ok=True)
raw=Path('raw')
entries=[r for r in map(json.loads,Path('archive-index.jsonl').read_text().splitlines()) if r.get('name','').endswith('.mat') and ('_D' not in r['name'] or '_D00_' in r['name'])]
login,password,archive=json.loads(Path('/dev/shm/dronerfa-readonly').read_text())
primary=next(Path('.').glob('*.download.rar'),None)
prefix_path=folder/'prefix'
if not prefix_path.exists():
    with primary.open('rb') as f: prefix_path.write_bytes(f.read(29))
prefix=prefix_path.read_bytes()
assert len(prefix)==29 and prefix.startswith(b'Rar!')
def fetch(row):
    name=Path(row['name']).name
    dest=folder/(name+'.rar')
    ledger=folder/(name+'.chunks')
    size=row['next']-row['header']
    starts=list(range(0,size,CHUNK))
    if not ledger.exists() or not dest.exists():
        with dest.open('wb') as f:
            f.write(prefix)
            f.truncate(len(prefix)+size)
        ledger.write_text('')
    done={int(n) for n in ledger.read_text().splitlines() if n.isdecimal()}
    todo=[s for s in starts if s not in done]
    guard=threading.Lock()
    with dest.open('r+b',buffering=0) as target,ledger.open('a') as log:
        def persist(pos, data):
            if len(data) != min(CHUNK, size - pos):
                raise IOError("Truncated HTTPS range")
            if os.pwrite(target.fileno(), data, len(prefix) + pos) != len(data):
                raise IOError("Short disk write")
            with guard:
                os.fdatasync(target.fileno())
                print(pos, file=log, flush=True)
                os.fsync(log.fileno())

        def transfer(positions):
            fetch_http_spans(positions, row["header"], size, persist)

        step=max(1,(len(todo)+pool_size-1)//pool_size)
        with ThreadPoolExecutor(pool_size) as executor:
            list(executor.map(transfer,[todo[i:i+step] for i in range(0,len(todo),step)]))
        if {int(n) for n in ledger.read_text().splitlines()}!=set(starts): raise IOError('incomplete ledger')
        end=bytes.fromhex('03050000')
        target.seek(len(prefix)+size)
        target.write(zlib.crc32(end).to_bytes(4,'little')+end)
    temp=folder/(name+'.partial')
    extract_one(dest,temp,row)
    digest=check(temp,row['size'])
    if not (raw/name).exists(): os.link(temp,raw/name)
    with (folder/'verified.jsonl').open('a') as f:
        print(json.dumps(dict(name=name,sha256=digest,packed=row['packed'])),file=f,flush=True)
        os.fsync(f.fileno())
    temp.unlink(); dest.unlink(); ledger.unlink()
    print('verified',name,time.time(),flush=True)
while True:
    missing=[r for r in entries if not (raw/Path(r['name']).name).exists() and not Path(Path(r['name']).name).exists()]
    if len(missing)<=32: break
    row=missing[len(missing)//4]
    partial_names = {f.name.removesuffix('.chunks') for f in folder.glob('*.chunks')}
    row = next((candidate for candidate in missing if Path(candidate['name']).name in partial_names), row)
    if disk_usage('.').free<row['size']+row['packed']+(14<<30): raise RuntimeError('insufficient local storage')
    fetch(row)

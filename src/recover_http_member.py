"""Fetch future archive members using bounded FTP workers alongside the primary transfer."""
import os, json, time, zlib, threading, sys, fcntl
from ftplib import FTP
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import disk_usage
from fetch_member import extract_one, CHUNK, read_chunk
from acquire import check
from itertools import groupby
pool_size=int(sys.argv[1])
lock=open('.parallel-http.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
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
        def transfer(positions):
            for _,run in groupby(enumerate(positions),key=lambda item:item[1]-CHUNK*item[0]):
                span=[i for _,i in run]
                with FTP(timeout=35) as f:
                    f.connect('ftp.scidb.cn',2121)
                    f.login(login,password)
                    f.voidcmd('TYPE I')
                    sock=f.transfercmd('RETR '+archive,rest=row['header']+span[0])
                    with sock, sock.makefile('rb') as stream:
                        for pos in span:
                            count=min(CHUNK,size-pos)
                            data=read_chunk(stream,count)
                            if len(data)!=count: raise IOError('short read')
                            if os.pwrite(target.fileno(),data,len(prefix)+pos)!=count: raise IOError('short write')
                            with guard:
                                os.fdatasync(target.fileno())
                                print(pos,file=log,flush=True)
                                os.fsync(log.fileno())
                    f.close()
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
    if len(missing)<=24: break
    chosen = 'T0110_D00_S1110.mat'
    if (raw / chosen).exists():
        break
    row = next(row for row in missing if Path(row['name']).name == chosen)
    if disk_usage('.').free<row['size']+row['packed']+(14<<30): raise RuntimeError('insufficient local storage')
    fetch(row)
    break

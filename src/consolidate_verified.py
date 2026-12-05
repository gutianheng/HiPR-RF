"""Make prefetch receipts visible to the primary acquisition and indexing logs."""
import json,os
from pathlib import Path
root=Path.cwd()
index=root/'record-sha256.jsonl'
existing={r['name']:r for r in map(json.loads,index.read_text().splitlines())}
rows={Path(r['name']).name:r for r in map(json.loads,(root/'archive-index.jsonl').read_text().splitlines()) if r.get('name','').endswith('.mat')}
for lane in ('ftp-middle','ftp-prefetch','http-parallel','ftp-extra','ftp-surge','local-import','local-relay','ftp-boost'):
    receipts=root/lane/'verified.jsonl'
    if not receipts.exists(): continue
    for r in map(json.loads,receipts.read_text().splitlines()):
        name=r['name']; final=root/'raw'/name
        if name in existing:
            if existing[name]['sha256']!=r['sha256']: raise ValueError('hash disagreement '+name)
            continue
        if final.stat().st_size!=rows[name]['size']: raise ValueError('wrong size '+name)
        saved=dict(name=name,path=str(final),size=rows[name]['size'],sha256=r['sha256'])
        with index.open('a') as f:
            f.write(json.dumps(saved)+'\n'); f.flush(); os.fsync(f.fileno())
        existing[name]=saved
        print('registered '+name,flush=True)

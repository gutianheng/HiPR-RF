import json,time
from pathlib import Path
rows={Path(r['name']).name:r for r in map(json.loads,Path('archive-index.jsonl').read_text().splitlines()) if r.get('name','').endswith('.mat')}
done=set(r['name'] for r in map(json.loads,Path('record-sha256.jsonl').read_text().splitlines()))
done_bytes=sum(rows[n]['packed'] for n in done)
for path in Path('.').glob('*.download.chunks'):
 name=path.name.removesuffix('.download.chunks')
 if name in done:continue
 row=rows[name]; length=row['next']-row['header']
 done_bytes+=sum(min(8<<20,length-int(p)) for p in set(path.read_text().splitlines()) if p.isdigit())
print(int(time.time()),len(done),done_bytes,flush=True)

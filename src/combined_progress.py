import json,time
from pathlib import Path
p=Path('.')
rows={Path(r['name']).name:r for r in map(json.loads,(p/'archive-index.jsonl').read_text().splitlines()) if r.get('name','').endswith('.mat') and ('_D' not in r['name'] or '_D00_' in r['name'])}
done=set()
for fp in (p/'record-sha256.jsonl', p/'ftp-prefetch'/'verified.jsonl',p/'ftp-middle'/'verified.jsonl',p/'http-parallel'/'verified.jsonl',p/'ftp-extra'/'verified.jsonl',p/'ftp-surge'/'verified.jsonl',p/'local-import'/'verified.jsonl',p/'local-relay'/'verified.jsonl',p/'ftp-boost'/'verified.jsonl'):
    if fp.exists(): done.update(r['name'] for r in map(json.loads, fp.read_text().splitlines()))
def blocks(pattern, suffix):
    by_name = {}
    for ledger in p.glob(pattern):
        name = ledger.name.removesuffix(suffix)
        if name in done or name not in rows or not ledger.with_suffix('.rar').is_file():
            continue
        try:
            lines = ledger.read_text().splitlines()
        except FileNotFoundError:
            continue
        row = rows[name]
        length = row['next'] - row['header']
        positions = {int(value) for value in lines if value.isdecimal()}
        by_name[name] = {pos for pos in positions if 0 <= pos < length and pos % (8 << 20) == 0}
    return by_name


def count(by_name):
    return sum(min(8 << 20, rows[name]['next'] - rows[name]['header'] - pos)
               for name, positions in by_name.items() for pos in positions)


main = blocks('*.download.chunks', '.download.chunks')
additional = {}
for lane in ('ftp-prefetch', 'ftp-middle', 'http-parallel', 'ftp-extra', 'ftp-surge', 'local-relay', 'ftp-boost'):
    for name, positions in blocks(lane + '/*.chunks', '.chunks').items():
        additional.setdefault(name, set()).update(positions - main.get(name, set()))
extra = count(additional)
total = sum(row['packed'] for row in rows.values())
received = sum(rows[name]['packed'] for name in done) + count(main) + extra
now = int(time.time())
deadline = 1795988967
required = (total - received) / (deadline - now) / 2**20 if now < deadline else None
print(json.dumps(dict(time=now, verified=len(done), received=received, extra_partial=extra,
                      deadline=deadline, required_MiBs=required, deadline_elapsed=now >= deadline)), flush=True)
